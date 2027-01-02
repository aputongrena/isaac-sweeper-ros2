"""v4 PPO 强化学习策略纯 NumPy 推理离线单元测试（零 PyTorch 依赖，CI 100% 绿灯）。"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

SRC_DIR = pathlib.Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_obstacles import build_default_room_walls, build_dynamic_scenarios  # noqa: E402
from rl_ppo_policy import (  # noqa: E402
    ACTION_DIM,
    DEFAULT_WEIGHTS_PATH,
    MAX_WEIGHTS_BYTES,
    N_RAYS,
    OBS_DIM,
    PPOPolicyConfig,
    RLPPOPolicy,
    V_MAX,
    V_MIN,
    W_MAX,
    build_observation_np,
    map_raw_action_to_cmd_np,
)


def _write_dummy_weights(path: pathlib.Path, *, seed: int = 0, bad_value: float | None = None) -> pathlib.Path:
    """生成轻量测试用 `.npz` 策略权重文件。"""
    rng = np.random.default_rng(seed)
    w0 = rng.normal(0.0, 0.1, (16, OBS_DIM)).astype(np.float32)
    b0 = np.zeros(16, dtype=np.float32)
    w1 = rng.normal(0.0, 0.1, (16, 16)).astype(np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = rng.normal(0.0, 0.1, (ACTION_DIM, 16)).astype(np.float32)
    b2 = np.zeros(ACTION_DIM, dtype=np.float32)
    if bad_value is not None:
        w2[0, 0] = np.float32(bad_value)
    np.savez_compressed(
        path,
        w0=w0,
        b0=b0,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        obs_dim=np.asarray(OBS_DIM, dtype=np.int32),
        act_dim=np.asarray(ACTION_DIM, dtype=np.int32),
    )
    return path


class TestRLPPOWeightsAndConfig:
    """权重文件体积、完整性与配置校验测试。"""

    def test_shipped_weights_exist_and_under_500kb(self) -> None:
        assert DEFAULT_WEIGHTS_PATH.exists(), f"缺少导出的轻量化权重：{DEFAULT_WEIGHTS_PATH}"
        size = DEFAULT_WEIGHTS_PATH.stat().st_size
        assert 0 < size < MAX_WEIGHTS_BYTES, f"权重体积 {size} bytes 超出 < 500 KB 限制"

    def test_missing_weights_raises_file_not_found(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(FileNotFoundError):
            RLPPOPolicy(tmp_path / "does_not_exist.npz")

    def test_nan_weight_rejected(self, tmp_path: pathlib.Path) -> None:
        bad = _write_dummy_weights(tmp_path / "bad_nan.npz", bad_value=float("nan"))
        with pytest.raises(ValueError):
            RLPPOPolicy(bad)

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"v_max": 0.0},
            {"v_min": 0.8, "v_max": 0.7},
            {"w_max": 0.0},
            {"max_accel_v": 0.0},
            {"max_decel_v": -1.0},
            {"max_accel_w": 0.0},
            {"dt": 0.0},
            {"robot_radius": -0.1},
            {"goal_tolerance": -0.1},
            {"max_lidar_range": 0.0},
            {"lookahead_near": 1.8, "lookahead_far": 1.0},
            {"v_max": float("nan")},
        ],
    )
    def test_invalid_policy_config_raises(self, bad_kwargs: dict) -> None:
        with pytest.raises(ValueError):
            RLPPOPolicy(DEFAULT_WEIGHTS_PATH, config=PPOPolicyConfig(**bad_kwargs))


class TestObservationAndBounds:
    """观测向量因果性、车体坐标系旋转与运动学边界裁剪测试。"""

    def test_observation_shape_and_finiteness_with_mixed_obstacles(self) -> None:
        path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        obs_list = list(build_default_room_walls(4.0)) + [
            (0.8, 0.2),                         # 静态点
            (1.2, -0.4, 0.20),                  # 静态圆
            (1.5, 0.1, 0.22, -0.4, 0.1),        # 动态行人
            (float("nan"), 0.0, 0.2, 0.0, 0.0), # 非法障碍应被安全忽略
            "invalid",
            None,
        ]
        obs, min_clr, _, _ = build_observation_np((0.0, 0.0, 0.0), (0.2, 0.0), path, obs_list)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert np.all((obs[:N_RAYS] >= 0.0) & (obs[:N_RAYS] <= 1.0))
        assert math.isfinite(min_clr)
        # 最近动态行人槽位（44..49）应精确写入车体坐标系相对位姿与速度
        assert obs[44] == pytest.approx(1.5 / 4.5, abs=1e-5)
        assert obs[45] == pytest.approx(0.1 / 4.5, abs=1e-5)
        assert obs[46] == pytest.approx(-0.4, abs=1e-5)
        assert obs[47] == pytest.approx(0.1, abs=1e-5)
        assert obs[48] == pytest.approx(0.22 / 0.5, abs=1e-5)
        assert obs[49] > 0.0

    def test_pedestrian_rotation_into_robot_frame(self) -> None:
        # 机器人朝向 +Y（yaw = pi/2），行人在世界 (0, 2) 处且速度 (-0.5, 0)
        # 转换到车体坐标：前方 dx_r = +2, 左方 dy_r = 0, vx_r = 0, vy_r = +0.5
        path = [(0.0, 0.0), (0.0, 3.0)]
        obs, _, _, _ = build_observation_np(
            (0.0, 0.0, math.pi / 2.0),
            (0.0, 0.0),
            path,
            [(0.0, 2.0, 0.20, -0.5, 0.0)],
        )
        assert obs[44] == pytest.approx(2.0 / 4.5, abs=1e-5)
        assert obs[45] == pytest.approx(0.0, abs=1e-5)
        assert obs[46] == pytest.approx(0.0, abs=1e-5)
        assert obs[47] == pytest.approx(0.5, abs=1e-5)

    def test_raw_action_mapping_extreme_and_nan_fallback(self) -> None:
        cfg = PPOPolicyConfig(apply_accel_limit=False)
        v_hi, w_hi = map_raw_action_to_cmd_np(np.array([1e6, 1e6], dtype=np.float32), cfg)
        v_lo, w_lo = map_raw_action_to_cmd_np(np.array([-1e6, -1e6], dtype=np.float32), cfg)
        assert V_MIN <= v_hi <= V_MAX and v_hi == pytest.approx(V_MAX, abs=1e-5)
        assert V_MIN <= v_lo <= V_MAX and v_lo == pytest.approx(V_MIN, abs=1e-5)
        assert w_hi == pytest.approx(W_MAX, abs=1e-5)
        assert w_lo == pytest.approx(-W_MAX, abs=1e-5)

        assert map_raw_action_to_cmd_np(np.array([float("nan"), 0.0]), cfg) == (0.0, 0.0)
        assert map_raw_action_to_cmd_np(np.array([0.0, float("inf")]), cfg) == (0.0, 0.0)
        assert map_raw_action_to_cmd_np(np.array([-float("inf"), 0.0]), cfg) == (0.0, 0.0)


class TestRLPPOPolicyInference:
    """确定性纯 NumPy 推理、兜底防护、边界约束与闭环烟雾测试。"""

    def test_deterministic_inference_repeated_calls(self) -> None:
        policy = RLPPOPolicy(DEFAULT_WEIGHTS_PATH)
        path = [(0.0 + 0.25 * i, 0.0) for i in range(12)]
        obs = list(build_default_room_walls(4.0)) + [(1.5, 0.2, 0.22, -0.35, -0.20)]
        c1 = policy.compute_cmd((-0.2, 0.0, 0.05), (0.3, 0.0), path, obs)
        c2 = policy.compute_cmd((-0.2, 0.0, 0.05), (0.3, 0.0), path, obs)
        assert c1 == c2
        assert math.isfinite(c1[0]) and math.isfinite(c1[1])
        assert policy.last_status == "TRACKING"
        assert len(policy.last_trajectory) == policy.cfg.rollout_steps + 1

    def test_invalid_inputs_and_empty_path_safe_stop(self) -> None:
        policy = RLPPOPolicy(DEFAULT_WEIGHTS_PATH)
        path = [(0.0, 0.0), (2.0, 0.0)]
        assert policy.compute_cmd(None, (0.0, 0.0), path) == (0.0, 0.0)
        assert policy.last_status == "INVALID_INPUT"
        assert policy.compute_cmd((float("nan"), 0.0, 0.0), (0.0, 0.0), path) == (0.0, 0.0)
        assert policy.last_status == "INVALID_INPUT"
        assert policy.compute_cmd((0.0, 0.0, 0.0), (0.0, float("inf")), path) == (0.0, 0.0)
        assert policy.last_status == "INVALID_INPUT"
        assert policy.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), []) == (0.0, 0.0)
        assert policy.last_status == "EMPTY_PATH"
        assert policy.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), [(float("nan"), 0.0)]) == (0.0, 0.0)
        assert policy.last_status == "EMPTY_PATH"

    def test_goal_reached_stops_and_reset_clears(self) -> None:
        policy = RLPPOPolicy(DEFAULT_WEIGHTS_PATH)
        path = [(0.0, 0.0), (1.0, 0.0)]
        assert policy.compute_cmd((0.92, 0.05, 0.0), (0.35, 0.0), path) == (0.0, 0.0)
        assert policy.last_status == "GOAL_REACHED"
        policy.reset()
        assert policy.last_status == "IDLE"
        assert policy.last_trajectory == []
        assert policy.last_obs is None

    def test_kinematic_and_accel_limits_enforced(self) -> None:
        policy = RLPPOPolicy(DEFAULT_WEIGHTS_PATH)
        cfg = policy.cfg
        path = [(0.0, 0.0), (3.0, 1.5)]
        rng = np.random.default_rng(123)
        for _ in range(30):
            pose = (
                float(rng.uniform(-3.0, 3.0)),
                float(rng.uniform(-3.0, 3.0)),
                float(rng.uniform(-math.pi, math.pi)),
            )
            vel = (
                float(rng.uniform(cfg.v_min, cfg.v_max)),
                float(rng.uniform(-cfg.w_max, cfg.w_max)),
            )
            obs = [
                (
                    float(rng.uniform(-3.0, 3.0)),
                    float(rng.uniform(-3.0, 3.0)),
                    float(rng.uniform(0.15, 0.30)),
                    float(rng.uniform(-0.8, 0.8)),
                    float(rng.uniform(-0.8, 0.8)),
                )
            ]
            v, w = policy.compute_cmd(pose, vel, path, obs)
            assert math.isfinite(v) and math.isfinite(w)
            assert cfg.v_min - 1e-6 <= v <= cfg.v_max + 1e-6
            assert -cfg.w_max - 1e-6 <= w <= cfg.w_max + 1e-6
            assert vel[0] - cfg.max_decel_v * cfg.dt - 1e-6 <= v <= vel[0] + cfg.max_accel_v * cfg.dt + 1e-6
            assert vel[1] - cfg.max_accel_w * cfg.dt - 1e-6 <= w <= vel[1] + cfg.max_accel_w * cfg.dt + 1e-6

    def test_closed_loop_crossing_pedestrian_smoke(self) -> None:
        policy = RLPPOPolicy(DEFAULT_WEIGHTS_PATH)
        sc = build_dynamic_scenarios()[0]  # ped_crossing_pingpong
        pose = sc.start
        vel = (0.0, 0.0)
        gx, gy = sc.path[-1]
        dt = 0.10
        reached = False
        min_clr = math.inf
        for step in range(sc.max_steps):
            t = step * dt
            obs = sc.planning_obstacles_at(t)
            for item in obs:
                if len(item) == 5:
                    d = math.hypot(pose[0] - item[0], pose[1] - item[1]) - item[2] - 0.17
                    min_clr = min(min_clr, d)
            if math.hypot(gx - pose[0], gy - pose[1]) <= 0.28:
                reached = True
                break
            v, w = policy.compute_cmd(pose, vel, sc.path, obs)
            assert math.isfinite(v) and math.isfinite(w)
            nx = pose[0] + v * math.cos(pose[2]) * dt
            ny = pose[1] + v * math.sin(pose[2]) * dt
            nyaw = math.atan2(math.sin(pose[2] + w * dt), math.cos(pose[2] + w * dt))
            pose, vel = (nx, ny, nyaw), (v, w)
        assert reached is True
        assert min_clr > 0.0

    def test_torch_numpy_parity_when_available(self) -> None:
        torch = pytest.importorskip("torch")
        policy = RLPPOPolicy(DEFAULT_WEIGHTS_PATH)
        path = [(0.0 + 0.25 * i, 0.0) for i in range(12)]
        obs_list = list(build_default_room_walls(4.0)) + [(1.6, 0.15, 0.22, -0.35, -0.10)]
        obs, _, _, _ = build_observation_np((0.0, 0.0, 0.0), (0.25, 0.0), path, obs_list)
        raw_np = policy.forward_raw(obs)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        with torch.no_grad():
            x = torch.from_numpy(obs).to(device)
            h0 = torch.tanh(x @ torch.from_numpy(policy.w0).to(device).T + torch.from_numpy(policy.b0).to(device))
            h1 = torch.tanh(h0 @ torch.from_numpy(policy.w1).to(device).T + torch.from_numpy(policy.b1).to(device))
            raw_th = (h1 @ torch.from_numpy(policy.w2).to(device).T + torch.from_numpy(policy.b2).to(device)).cpu().numpy()
        assert np.max(np.abs(raw_np - raw_th)) < 1e-5
