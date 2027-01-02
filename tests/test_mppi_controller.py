"""GPU/CPU 双后端 MPPI 采样控制器离线单元测试（无 GPU CI 100% 可跑）。"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

SRC_DIR = pathlib.Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dwa_local_planner import Costmap2D, InflationConfig  # noqa: E402
from dynamic_obstacles import DynamicObstacle, build_default_room_walls, build_dynamic_scenarios  # noqa: E402
from mppi_controller import (  # noqa: E402
    CUDA_AVAILABLE,
    TORCH_AVAILABLE,
    MPPIConfig,
    MPPIController,
    parse_obstacles_with_velocity,
    resolve_backend,
)


class TestMPPIConfigAndBackend:
    """配置参数校验与后端解析边界测试。"""

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"v_max": 0.0},
            {"v_max": -1.0},
            {"v_min": 0.9, "v_max": 0.7},
            {"w_max": 0.0},
            {"max_accel_v": 0.0},
            {"max_decel_v": -0.5},
            {"max_accel_w": 0.0},
            {"dt": 0.0},
            {"sim_dt": -0.1},
            {"horizon_steps": 0},
            {"num_samples": 0},
            {"lambda_temp": 0.0},
            {"sigma_v": -0.1},
            {"sigma_w": -0.1},
            {"noise_corr": 1.0},
            {"noise_corr": -0.05},
            {"robot_radius": -0.01},
            {"safety_margin": -0.01},
            {"dynamic_margin_growth": -0.01},
            {"clearance_band": 0.0},
            {"clearance_decay": 0.0},
            {"collision_penalty": 0.0},
            {"weight_goal": -1.0},
            {"emergency_horizon_steps": 0},
            {"record_fan_count": -1},
            {"v_max": float("nan")},
            {"lambda_temp": float("inf")},
        ],
    )
    def test_invalid_config_raises(self, bad_kwargs: dict) -> None:
        with pytest.raises(ValueError):
            MPPIController(MPPIConfig(**bad_kwargs), backend="numpy")

    def test_invalid_backend_raises(self) -> None:
        with pytest.raises(ValueError):
            resolve_backend("quantum_gpu")

    def test_numpy_backend_always_available(self) -> None:
        assert resolve_backend("numpy") == "numpy"
        assert resolve_backend("cpu") == "numpy"

    def test_cuda_backend_guard_when_unavailable(self) -> None:
        if not (TORCH_AVAILABLE and CUDA_AVAILABLE):
            with pytest.raises(RuntimeError):
                resolve_backend("cuda")
        else:
            assert resolve_backend("cuda") == "cuda"


class TestObstacleParsing:
    """混合静态/动态与畸形障碍输入清洗测试。"""

    def test_parses_all_obstacle_formats_and_skips_bad(self) -> None:
        raw = [
            (1.0, 2.0),                     # 点
            (0.5, -0.5, 0.2),               # 静态圆
            (2.0, 1.0, -1.0, 1.0),          # 反转 AABB 盒应自动排序
            (0.0, 0.5, 0.22, -0.3, 0.4),    # 带速度动态圆
            (float("nan"), 0.0, 0.2),       # 非法值跳过
            (0.0, 0.0, 0.2, float("inf"), 0.0),
            "bad_string",
            None,
            (1.0,),
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        ]
        parsed = parse_obstacles_with_velocity(raw)
        assert parsed.points == [(1.0, 2.0)]
        assert parsed.static_circles == [(0.5, -0.5, 0.2)]
        assert parsed.boxes == [(1.0, 2.0, -1.0, 1.0)]
        assert parsed.dynamic_circles == [(0.0, 0.5, 0.22, -0.3, 0.4)]

    def test_none_and_non_iterable_obstacles(self) -> None:
        assert parse_obstacles_with_velocity(None).static_circles == []
        assert parse_obstacles_with_velocity(123).boxes == []
        assert parse_obstacles_with_velocity("abc").points == []


class TestMPPIControllerBehavior:
    """MPPI 核心控制语义、约束、动态避让、兜底与确定性测试。"""

    def test_invalid_inputs_and_empty_path_safe_stop(self) -> None:
        ctrl = MPPIController(MPPIConfig(num_samples=64, horizon_steps=10), backend="numpy")
        path = [(0.0, 0.0), (2.0, 0.0)]
        assert ctrl.compute_cmd(None, (0.0, 0.0), path) == (0.0, 0.0)
        assert ctrl.last_status == "INVALID_INPUT"
        assert ctrl.compute_cmd((float("nan"), 0.0, 0.0), (0.0, 0.0), path) == (0.0, 0.0)
        assert ctrl.last_status == "INVALID_INPUT"
        assert ctrl.compute_cmd((0.0, 0.0, 0.0), (0.0, float("inf")), path) == (0.0, 0.0)
        assert ctrl.last_status == "INVALID_INPUT"
        assert ctrl.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), []) == (0.0, 0.0)
        assert ctrl.last_status == "EMPTY_PATH"
        assert ctrl.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), [(float("nan"), 0.0)]) == (0.0, 0.0)
        assert ctrl.last_status == "EMPTY_PATH"

    def test_goal_reached_stops_immediately(self) -> None:
        ctrl = MPPIController(MPPIConfig(num_samples=64, horizon_steps=10), backend="numpy")
        path = [(0.0, 0.0), (1.0, 0.0)]
        assert ctrl.compute_cmd((0.92, 0.05, 0.0), (0.3, 0.0), path) == (0.0, 0.0)
        assert ctrl.last_status == "GOAL_REACHED"
        # 显式传入较小 dist_goal 也应立即停靠
        assert ctrl.compute_cmd((0.0, 0.0, 0.0), (0.3, 0.0), path, dist_goal=0.10) == (0.0, 0.0)
        assert ctrl.last_status == "GOAL_REACHED"

    def test_straight_free_space_accelerates_toward_goal(self) -> None:
        ctrl = MPPIController(MPPIConfig(num_samples=128, horizon_steps=14, seed=7), backend="numpy")
        path = [(0.0 + 0.25 * i, 0.0) for i in range(13)]
        v, w = ctrl.compute_cmd((0.0, 0.0, 0.0), (0.2, 0.0), path, [])
        assert ctrl.last_status == "TRACKING"
        assert v > 0.20
        assert abs(w) < 0.25
        assert len(ctrl.last_trajectory) == 15
        assert len(ctrl.last_rollouts) > 0

    def test_output_strictly_respects_velocity_and_accel_limits(self) -> None:
        cfg = MPPIConfig(
            v_min=0.0,
            v_max=0.60,
            w_max=0.90,
            max_accel_v=1.0,
            max_decel_v=1.5,
            max_accel_w=2.0,
            dt=0.10,
            num_samples=128,
            horizon_steps=12,
            seed=11,
        )
        ctrl = MPPIController(cfg, backend="numpy")
        path = [(0.0, 0.0), (2.0, 1.5)]
        v_cur, w_cur = 0.20, -0.10
        v, w = ctrl.compute_cmd((0.0, 0.0, 0.0), (v_cur, w_cur), path, [])
        assert cfg.v_min - 1e-6 <= v <= cfg.v_max + 1e-6
        assert -cfg.w_max - 1e-6 <= w <= cfg.w_max + 1e-6
        assert v_cur - cfg.max_decel_v * cfg.dt - 1e-6 <= v <= v_cur + cfg.max_accel_v * cfg.dt + 1e-6
        assert w_cur - cfg.max_accel_w * cfg.dt - 1e-6 <= w <= w_cur + cfg.max_accel_w * cfg.dt + 1e-6

    def test_seed_determinism_and_reset(self) -> None:
        cfg = MPPIConfig(num_samples=96, horizon_steps=12, seed=99)
        path = [(0.0 + 0.25 * i, 0.0) for i in range(12)]
        obs = [(1.2, 0.12, 0.22, 0.0, -0.3)]
        c1 = MPPIController(cfg, backend="numpy")
        c2 = MPPIController(cfg, backend="numpy")
        assert c1.compute_cmd((0.0, 0.0, 0.0), (0.2, 0.0), path, obs) == pytest.approx(
            c2.compute_cmd((0.0, 0.0, 0.0), (0.2, 0.0), path, obs),
            abs=1e-6,
        )
        c1.reset()
        assert c1.last_status == "IDLE"
        assert c1.last_trajectory == []
        assert c1.last_rollouts == []

    def test_trapped_in_lethal_box_triggers_emergency_stop(self) -> None:
        ctrl = MPPIController(MPPIConfig(num_samples=96, horizon_steps=10, seed=5), backend="numpy")
        # 四个方向贴身合围，任何运动都必定立即碰撞
        trapped_obs = [
            (0.20, 0.0, 0.12),
            (-0.20, 0.0, 0.12),
            (0.0, 0.20, 0.12),
            (0.0, -0.20, 0.12),
        ]
        path = [(0.0, 0.0), (2.0, 0.0)]
        v, w = ctrl.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), path, trapped_obs)
        assert (v, w) == (0.0, 0.0)
        assert ctrl.last_status == "EMERGENCY_STOP"

    def test_avoids_incoming_dynamic_pedestrian(self) -> None:
        ctrl = MPPIController(MPPIConfig(num_samples=256, horizon_steps=18, seed=42), backend="numpy")
        path = [(0.0 + 0.25 * i, 0.0) for i in range(13)]
        # 行人从 1.80 m 处迎面走来（前向差速轮物理可规避距离），控制器应主动转向绕行保持正净距
        obs = [(1.80, 0.02, 0.22, -0.45, 0.0)]
        v, w = ctrl.compute_cmd((0.0, 0.0, 0.0), (0.35, 0.0), path, obs)
        assert ctrl.last_status in ("TRACKING", "TRACKING_BIMODAL_GUARD")
        assert abs(w) > 0.05 or v < 0.35
        assert ctrl.last_min_clearance > 0.0
        assert ctrl.last_feasible_ratio > 0.0

    def test_bimodal_headon_evasive_anchor_keeps_clearance(self) -> None:
        # 低采样数 K=64 + 对称迎面行人，验证结构化避障锚点能找到无碰绕行弧
        ctrl = MPPIController(MPPIConfig(num_samples=64, horizon_steps=18, seed=1), backend="numpy")
        path = [(0.0 + 0.25 * i, 0.0) for i in range(13)]
        obs = [(2.00, 0.0, 0.22, -0.40, 0.0)]
        v, w = ctrl.compute_cmd((0.0, 0.0, 0.0), (0.40, 0.0), path, obs)
        assert ctrl.last_status in ("TRACKING", "TRACKING_BIMODAL_GUARD")
        assert math.isfinite(v) and math.isfinite(w)
        assert ctrl.last_min_clearance > 0.0

    def test_rollout_fan_structure_valid_for_viewer(self) -> None:
        cfg = MPPIConfig(num_samples=128, horizon_steps=14, record_fan_count=16, seed=3)
        ctrl = MPPIController(cfg, backend="numpy")
        path = [(0.0, 0.0), (2.5, 0.0)]
        ctrl.compute_cmd((0.0, 0.0, 0.0), (0.25, 0.0), path, [(1.3, 0.1, 0.22)])
        assert 1 <= len(ctrl.last_rollouts) <= 16
        for item in ctrl.last_rollouts:
            assert 0.0 <= item["w"] <= 1.0
            assert isinstance(item["safe"], bool)
            assert len(item["pts"]) >= 2

    def test_accepts_costmap_directly_and_avoids_wall(self) -> None:
        walls = build_default_room_walls(4.0)
        cm = Costmap2D.from_obstacles(
            list(walls) + [(1.0, 0.0, 0.30)],
            width=160,
            height=160,
            origin_x=-4.0,
            origin_y=-4.0,
            resolution=0.05,
            inflation=InflationConfig(robot_radius=0.17, inflation_radius=0.50, cost_scaling_factor=5.0),
        )
        ctrl = MPPIController(MPPIConfig(num_samples=128, horizon_steps=14, seed=9), backend="numpy")
        path = [(0.0 + 0.25 * i, 0.0) for i in range(11)]
        v, w = ctrl.compute_cmd((0.0, 0.0, 0.0), (0.2, 0.0), path, cm)
        assert ctrl.last_status in ("TRACKING", "TRACKING_BIMODAL_GUARD")
        assert math.isfinite(v) and math.isfinite(w)

    def test_closed_loop_crossing_pedestrian_numpy_smoke(self) -> None:
        sc = build_dynamic_scenarios()[0]  # ped_crossing_pingpong
        ctrl = MPPIController(MPPIConfig(num_samples=128, horizon_steps=18, record_fan_count=0, seed=42), backend="numpy")
        pose = sc.start
        vel = (0.0, 0.0)
        gx, gy = sc.path[-1]
        min_clr = math.inf
        reached = False
        dt = 0.10
        for step in range(220):
            t = step * dt
            if math.hypot(gx - pose[0], gy - pose[1]) <= 0.28:
                reached = True
                break
            obs = sc.planning_obstacles_at(t)
            for item in obs:
                if len(item) == 5:
                    d = math.hypot(pose[0] - item[0], pose[1] - item[1]) - item[2] - 0.17
                    min_clr = min(min_clr, d)
            v, w = ctrl.compute_cmd(pose, vel, sc.path, obs)
            nx = pose[0] + v * math.cos(pose[2]) * dt
            ny = pose[1] + v * math.sin(pose[2]) * dt
            nyaw = math.atan2(math.sin(pose[2] + w * dt), math.cos(pose[2] + w * dt))
            pose, vel = (nx, ny, nyaw), (v, w)
        assert reached is True
        assert min_clr > 0.0

    def test_torch_cpu_or_cuda_parity_when_available(self) -> None:
        if not TORCH_AVAILABLE:
            pytest.skip("PyTorch not installed in offline CI")
        import torch

        cfg = MPPIConfig(num_samples=128, horizon_steps=12, record_fan_count=0, seed=21)
        rng = np.random.default_rng(21)
        noise = rng.standard_normal((1, cfg.num_samples, cfg.horizon_steps, 2), dtype=np.float32)
        noise[..., 0] *= np.float32(cfg.sigma_v)
        noise[..., 1] *= np.float32(cfg.sigma_w)
        path = [(0.0 + 0.25 * i, 0.0) for i in range(10)]
        obs = [(1.1, 0.15, 0.22, 0.0, -0.3)]

        c_np = MPPIController(cfg, backend="numpy")
        c_th = MPPIController(cfg, backend="cuda" if CUDA_AVAILABLE else "torch")
        v_np, w_np = c_np.compute_cmd((0.0, 0.0, 0.0), (0.25, 0.0), path, obs, external_noise=noise)
        v_th, w_th = c_th.compute_cmd((0.0, 0.0, 0.0), (0.25, 0.0), path, obs, external_noise=torch.from_numpy(noise))
        assert abs(v_np - v_th) < 1e-3
        assert abs(w_np - w_th) < 1e-3


class TestViewerV3Export:
    """v3 双语离线交互回放器（动态行人开关 + MPPI 采样束 + GPU 看板）导出测试。"""

    def test_viewer_v3_bilingual_dynamic_and_zero_cdn(self, tmp_path: pathlib.Path) -> None:
        from benchmark_planners import run_benchmark_with_traces
        from benchmark_viewer import export_html_viewer

        _, _, legacy_payload = run_benchmark_with_traces()
        fake_v3_report = {
            "hardware": {
                "gpu_name": "NVIDIA GeForce RTX 5090",
                "torch": "2.11.0+cu128",
                "cuda_version": "12.8",
                "gpu_total_vram_mib": 32607.0,
            },
            "summaries": [],
            "scaling": {"single_env_gpu": [], "batched_env_gpu": [], "single_env_cpu_numpy": []},
            "parity": {"abs_diff_v": 0.0, "abs_diff_w": 0.0},
        }
        fake_v3_traces = {
            "scenarios": [
                {
                    "name": "ped_crossing_pingpong",
                    "description": "往返行人",
                    "description_en": "Ping-pong pedestrian",
                    "dynamic": True,
                    "path": [[0.0, 0.0], [2.0, 0.0]],
                    "smoothed_path": [[0.0, 0.0], [2.0, 0.0]],
                    "costmap_id": "walls_only",
                    "goal": [2.0, 0.0],
                    "runs": {
                        "DWA": {"reached": True, "collided": False, "sim_time_s": 1.0, "steps": 10, "min_clearance_m": 0.2, "avg_time_ms": 1.0, "frames": [{"t": 0.0, "p": [0.0, 0.0, 0.0], "v": 0.0, "w": 0.0, "clr": 0.5, "st": "TRACKING", "arc": [], "fan": [], "obs": [[1.0, 0.0, 0.22, 0.0, 0.5]]}]},
                        "Smoothed + DWA": {"reached": True, "collided": False, "sim_time_s": 1.0, "steps": 10, "min_clearance_m": 0.2, "avg_time_ms": 1.0, "frames": [{"t": 0.0, "p": [0.0, 0.0, 0.0], "v": 0.0, "w": 0.0, "clr": 0.5, "st": "TRACKING", "arc": [], "fan": [], "obs": [[1.0, 0.0, 0.22, 0.0, 0.5]]}]},
                        "GPU-MPPI": {"reached": True, "collided": False, "sim_time_s": 1.0, "steps": 10, "min_clearance_m": 0.3, "avg_time_ms": 0.5, "frames": [{"t": 0.0, "p": [0.0, 0.0, 0.0], "v": 0.0, "w": 0.0, "clr": 0.5, "st": "TRACKING", "arc": [[0.0, 0.0], [0.5, 0.1]], "fan": [{"w": 1.0, "safe": True, "pts": [[0.0, 0.0], [0.5, 0.1]]}], "obs": [[1.0, 0.0, 0.22, 0.0, 0.5]]}]},
                    },
                }
            ]
        }
        out = export_html_viewer(
            legacy_payload,
            tmp_path / "viewer_v3.html",
            v3_report=fake_v3_report,
            v3_traces=fake_v3_traces,
        )
        html = out.read_text(encoding="utf-8")
        assert "http://" not in html and "https://" not in html
        assert "btn-lang" in html
        assert "tgl-dynamic-mode" in html
        assert "tgl-mppi-fan" in html
        assert "gpu-panel" in html
        assert "ped_crossing_pingpong" in html
        assert "Ping-pong pedestrian" in html
        assert "NVIDIA GeForce RTX 5090" in html
