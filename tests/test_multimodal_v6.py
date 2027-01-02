"""v6 多模态（局部 32×32 双通道旋转栅格 CNN + 激光 MLP）离线单元测试。"""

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
from multimodal_nav_policy import (  # noqa: E402
    DEFAULT_WEIGHTS_V6_PATH,
    GRID_CHANNELS,
    GRID_LOCAL_X_NP,
    GRID_LOCAL_Y_NP,
    GRID_SIZE,
    MAX_WEIGHTS_V6_BYTES,
    MultimodalNavPolicy,
    MultimodalPolicyConfig,
    VEC_OBS_DIM,
    _conv2d_s2_p1_relu_np,
    build_egocentric_grid_np,
    build_multimodal_obs_np,
)
from rl_ppo_policy import N_RAYS, V_MAX, V_MIN, W_MAX, _parse_obstacles_np  # noqa: E402
from safety_shield import SafetyShield, ShieldedPolicy  # noqa: E402


class TestMultimodalV6WeightsAndConfig:
    def test_shipped_weights_under_800kb(self) -> None:
        assert DEFAULT_WEIGHTS_V6_PATH.exists(), f"缺少 v6 权重：{DEFAULT_WEIGHTS_V6_PATH}"
        sz = DEFAULT_WEIGHTS_V6_PATH.stat().st_size
        assert 0 < sz < MAX_WEIGHTS_V6_BYTES, f"v6 权重 {sz} B 超出 < 800 KB 限制"
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        assert pol.weights_bytes == sz

    def test_missing_weights_raises(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(FileNotFoundError):
            MultimodalNavPolicy(tmp_path / "missing_v6.npz")

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"v_max": 0.0},
            {"v_min": 0.9, "v_max": 0.7},
            {"w_max": 0.0},
            {"max_accel_v": 0.0},
            {"max_decel_v": -1.0},
            {"dt": 0.0},
            {"lookahead_near": 2.0, "lookahead_far": 1.0},
            {"v_max": float("nan")},
        ],
    )
    def test_invalid_config_raises(self, bad_kwargs: dict) -> None:
        with pytest.raises(ValueError):
            MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH, config=MultimodalPolicyConfig(**bad_kwargs))


class TestEgocentricGridAndConv2D:
    def test_grid_shape_dtype_and_range(self) -> None:
        obs = list(build_default_room_walls(4.0)) + [(1.5, 0.2, 0.22, -0.3, 0.0)]
        boxes, circles = _parse_obstacles_np(obs)
        grid = build_egocentric_grid_np((0.0, 0.0, 0.0), boxes, circles)
        assert grid.shape == (GRID_CHANNELS, GRID_SIZE, GRID_SIZE)
        assert grid.dtype == np.float32
        assert np.all(np.isfinite(grid))
        assert np.all((grid >= 0.0) & (grid <= 1.0))

    def test_static_obstacle_rotates_into_ego_front(self) -> None:
        # 机器人朝向 +Y (pi/2)，静态圆在世界 (0, 2.0) -> 车体正前方 (+2.0, 0)
        boxes, circles = _parse_obstacles_np([(0.0, 2.0, 0.25)])
        grid = build_egocentric_grid_np((0.0, 0.0, math.pi / 2.0), boxes, circles)
        # 因圆盘及半机器人膨胀半径约 0.335 m 均饱和为 1.0，用加权质心校验旋转对齐精度
        w_sum = float(np.sum(grid[0]))
        assert w_sum > 0.0
        cx = float(np.sum(grid[0] * GRID_LOCAL_X_NP) / w_sum)
        cy = float(np.sum(grid[0] * GRID_LOCAL_Y_NP) / w_sum)
        assert abs(cx - 2.0) <= 0.08
        assert abs(cy - 0.0) <= 0.08
        assert float(np.max(grid[0])) == pytest.approx(1.0, abs=1e-5)

    def test_dynamic_pedestrian_heatmap_leads_along_velocity(self) -> None:
        # 行人位于前方 (1.0, 0.0)，沿 +Y（左）以 0.8 m/s 移动 -> 左侧热力图应显著高于右侧
        boxes, circles = _parse_obstacles_np([(1.0, 0.0, 0.22, 0.0, 0.8)])
        grid = build_egocentric_grid_np((0.0, 0.0, 0.0), boxes, circles)
        mid = GRID_SIZE // 2
        assert float(np.sum(grid[1, :, mid:])) > float(np.sum(grid[1, :, :mid])) * 1.5

    def test_conv2d_s2_p1_relu_exact_reference(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, (2, 8, 8)).astype(np.float32)
        w = rng.normal(0.0, 0.3, (4, 2, 3, 3)).astype(np.float32)
        b = rng.normal(0.0, 0.1, (4,)).astype(np.float32)
        out = _conv2d_s2_p1_relu_np(x, w, b)
        assert out.shape == (4, 4, 4)

        # 手工参考卷积核逐元素核对
        pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        ref = np.zeros((4, 4, 4), dtype=np.float32)
        for oc in range(4):
            for r in range(4):
                for c in range(4):
                    patch = pad[:, 2 * r : 2 * r + 3, 2 * c : 2 * c + 3]
                    ref[oc, r, c] = max(0.0, float(np.sum(patch * w[oc]) + b[oc]))
        assert np.allclose(out, ref, atol=1e-5)

    def test_multimodal_obs_vec_dim_and_lidar_override(self) -> None:
        path = [(0.0, 0.0), (2.0, 0.0)]
        occluded = np.ones(N_RAYS, dtype=np.float32)
        grid, vec, min_clr = build_multimodal_obs_np(
            (0.0, 0.0, 0.0), (0.2, 0.0), path, [(1.2, 0.0, 0.22, -0.3, 0.0)], lidar_override=occluded
        )
        assert grid.shape == (2, 32, 32)
        assert vec.shape == (VEC_OBS_DIM,)
        assert np.allclose(vec[:N_RAYS], 1.0)
        assert float(np.max(grid[1])) > 0.5  # 即使激光全盲，局部动态热力图仍完整可见
        assert math.isfinite(min_clr)


class TestMultimodalV6PolicyInference:
    def test_deterministic_inference_and_reset(self) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        sc = build_dynamic_scenarios()[0]
        obs = sc.planning_obstacles_at(1.0)
        c1 = pol.compute_cmd(sc.start, (0.2, 0.0), sc.path, obs)
        c2 = pol.compute_cmd(sc.start, (0.2, 0.0), sc.path, obs)
        assert c1 == c2
        assert pol.last_status == "TRACKING"
        pol.reset()
        assert pol.last_status == "IDLE"
        assert pol.last_grid is None

    def test_nan_invalid_empty_path_safe_stop(self) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        path = [(0.0, 0.0), (2.0, 0.0)]
        assert pol.compute_cmd((float("nan"), 0.0, 0.0), (0.0, 0.0), path, []) == (0.0, 0.0)
        assert pol.last_status == "INVALID_INPUT"
        assert pol.compute_cmd((0.0, 0.0, 0.0), (float("inf"), 0.0), path, []) == (0.0, 0.0)
        assert pol.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), [], []) == (0.0, 0.0)
        assert pol.last_status == "EMPTY_PATH"
        assert pol.compute_cmd((0.95, 0.0, 0.0), (0.2, 0.0), [(0.0, 0.0), (1.0, 0.0)], []) == (0.0, 0.0)
        assert pol.last_status == "GOAL_REACHED"

    def test_kinematic_bounds_under_full_lidar_occlusion(self) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        path = [(0.0, 0.0), (2.5, 0.5)]
        obs = list(build_default_room_walls(4.0)) + [(1.1, 0.1, 0.22, -0.4, -0.1)]
        blind = np.ones(N_RAYS, dtype=np.float32)
        v, w = pol.compute_cmd((0.0, 0.0, 0.0), (0.3, 0.0), path, obs, lidar_override=blind)
        assert math.isfinite(v) and math.isfinite(w)
        assert V_MIN - 1e-6 <= v <= V_MAX + 1e-6
        assert -W_MAX - 1e-6 <= w <= W_MAX + 1e-6

    def test_closed_loop_v6_plus_shield_crossing(self) -> None:
        pol = ShieldedPolicy(MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH), SafetyShield())
        sc = build_dynamic_scenarios()[0]
        pose, vel = sc.start, (0.0, 0.0)
        gx, gy = sc.path[-1]
        reached = collided = False
        for step in range(sc.max_steps):
            obs = sc.planning_obstacles_at(step * 0.1)
            for item in obs:
                if len(item) in (3, 5):
                    if math.hypot(pose[0] - item[0], pose[1] - item[1]) - item[2] - 0.17 <= 0.0:
                        collided = True
            if math.hypot(gx - pose[0], gy - pose[1]) <= 0.28:
                reached = True
                break
            v, w = pol.compute_cmd(pose, vel, sc.path, obs)
            assert math.isfinite(v) and math.isfinite(w)
            nyaw = math.atan2(math.sin(pose[2] + w * 0.1), math.cos(pose[2] + w * 0.1))
            pose = (pose[0] + v * math.cos(pose[2]) * 0.1, pose[1] + v * math.sin(pose[2]) * 0.1, nyaw)
            vel = (v, w)
        assert reached is True
        assert collided is False

    def test_torch_numpy_conv_and_policy_parity(self) -> None:
        torch = pytest.importorskip("torch")
        torch.nn.functional
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        obs = list(build_default_room_walls(4.0)) + [(1.5, -0.2, 0.22, -0.3, 0.2)]
        grid, vec, _ = build_multimodal_obs_np((0.1, -0.1, 0.25), (0.3, -0.1), [(0.0, 0.0), (2.5, 0.0)], obs)
        raw_np = pol.forward_raw(grid, vec)
        with torch.no_grad():
            g = torch.from_numpy(grid[None, ...])
            v = torch.from_numpy(vec[None, ...])
            h = torch.relu(torch.nn.functional.conv2d(g, torch.from_numpy(pol.conv1_w), torch.from_numpy(pol.conv1_b), stride=2, padding=1))
            h = torch.relu(torch.nn.functional.conv2d(h, torch.from_numpy(pol.conv2_w), torch.from_numpy(pol.conv2_b), stride=2, padding=1))
            h = torch.relu(torch.nn.functional.conv2d(h, torch.from_numpy(pol.conv3_w), torch.from_numpy(pol.conv3_b), stride=2, padding=1))
            mid = h.shape[3] // 2
            cf = torch.cat([h.mean(dim=(2, 3)), h[:, :, :, mid:].mean(dim=(2, 3)) - h[:, :, :, :mid].mean(dim=(2, 3))], dim=-1)
            vf = torch.tanh(torch.tanh(v @ torch.from_numpy(pol.vec0_w).T + torch.from_numpy(pol.vec0_b)) @ torch.from_numpy(pol.vec1_w).T + torch.from_numpy(pol.vec1_b))
            ff = torch.tanh(torch.cat([cf, vf], dim=-1) @ torch.from_numpy(pol.fuse0_w).T + torch.from_numpy(pol.fuse0_b))
            raw_th = (ff @ torch.from_numpy(pol.head_w).T + torch.from_numpy(pol.head_b))[0].numpy()
        assert np.max(np.abs(raw_np - raw_th)) < 1e-4

    def test_nan_weight_and_bad_shape_rejected(self, tmp_path: pathlib.Path) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        bad_w = pol.conv1_w.copy()
        bad_w[0, 0, 0, 0] = np.float32("nan")
        bad_path = tmp_path / "nan_v6.npz"
        np.savez_compressed(
            bad_path,
            conv1_w=bad_w, conv1_b=pol.conv1_b,
            conv2_w=pol.conv2_w, conv2_b=pol.conv2_b,
            conv3_w=pol.conv3_w, conv3_b=pol.conv3_b,
            vec0_w=pol.vec0_w, vec0_b=pol.vec0_b,
            vec1_w=pol.vec1_w, vec1_b=pol.vec1_b,
            fuse0_w=pol.fuse0_w, fuse0_b=pol.fuse0_b,
            head_w=pol.head_w, head_b=pol.head_b,
        )
        with pytest.raises(ValueError):
            MultimodalNavPolicy(bad_path)

        bad_shape_path = tmp_path / "shape_v6.npz"
        np.savez_compressed(
            bad_shape_path,
            conv1_w=np.zeros((8, 1, 3, 3), dtype=np.float32), conv1_b=np.zeros(8, dtype=np.float32),
            conv2_w=pol.conv2_w, conv2_b=pol.conv2_b,
            conv3_w=pol.conv3_w, conv3_b=pol.conv3_b,
            vec0_w=pol.vec0_w, vec0_b=pol.vec0_b,
            vec1_w=pol.vec1_w, vec1_b=pol.vec1_b,
            fuse0_w=pol.fuse0_w, fuse0_b=pol.fuse0_b,
            head_w=pol.head_w, head_b=pol.head_b,
        )
        with pytest.raises(ValueError):
            MultimodalNavPolicy(bad_shape_path)

    def test_encode_grid_lr_polarity_flip(self) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        boxes_l, cir_l = _parse_obstacles_np([(1.5, +1.0, 0.25)])
        boxes_r, cir_r = _parse_obstacles_np([(1.5, -1.0, 0.25)])
        gl = build_egocentric_grid_np((0.0, 0.0, 0.0), boxes_l, cir_l)
        gr = build_egocentric_grid_np((0.0, 0.0, 0.0), boxes_r, cir_r)
        fl = pol.encode_grid_np(gl)
        fr = pol.encode_grid_np(gr)
        assert fl.shape == (pol.conv3_w.shape[0] * 2,)
        assert np.all(np.isfinite(fl))
        # 对称镜像障碍应产生相反的左右极性差特征
        assert not np.allclose(fl[pol.conv3_w.shape[0] :], fr[pol.conv3_w.shape[0] :])

    def test_malformed_obstacles_ignored_in_multimodal_obs(self) -> None:
        grid, vec, min_clr = build_multimodal_obs_np(
            (0.0, 0.0, 0.0),
            (0.0, 0.0),
            [(0.0, 0.0), (2.0, 0.0)],
            [(float("nan"), 0.0, 0.2), "bad", None, (1.5, 0.2, 0.22, 0.0, 0.3)],
        )
        assert np.all(np.isfinite(grid))
        assert np.all(np.isfinite(vec))
        assert math.isfinite(min_clr)

    def test_randomized_accel_and_velocity_bounds(self) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        cfg = pol.cfg
        rng = np.random.default_rng(42)
        path = [(0.0, 0.0), (3.0, 1.0)]
        for _ in range(30):
            pose = (float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-math.pi, math.pi)))
            vel = (float(rng.uniform(cfg.v_min, cfg.v_max)), float(rng.uniform(-cfg.w_max, cfg.w_max)))
            obs = [(float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-2.5, 2.5)), 0.22, float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6)))]
            v, w = pol.compute_cmd(pose, vel, path, obs)
            assert math.isfinite(v) and math.isfinite(w)
            assert cfg.v_min - 1e-6 <= v <= cfg.v_max + 1e-6
            assert -cfg.w_max - 1e-6 <= w <= cfg.w_max + 1e-6
            assert vel[0] - cfg.max_decel_v * cfg.dt - 1e-6 <= v <= vel[0] + cfg.max_accel_v * cfg.dt + 1e-6
            assert vel[1] - cfg.max_accel_w * cfg.dt - 1e-6 <= w <= vel[1] + cfg.max_accel_w * cfg.dt + 1e-6

    def test_v6_full_cpu_occlusion_fallback_stable(self) -> None:
        pol = MultimodalNavPolicy(DEFAULT_WEIGHTS_V6_PATH)
        path = [(0.0, 0.0), (2.0, 0.0)]
        obs = list(build_default_room_walls(4.0))
        all_drop = np.ones(N_RAYS, dtype=np.float32)
        all_zero = np.zeros(N_RAYS, dtype=np.float32)
        c1 = pol.compute_cmd((0.0, 0.0, 0.0), (0.3, 0.0), path, obs, lidar_override=all_drop)
        c2 = pol.compute_cmd((0.0, 0.0, 0.0), (0.3, 0.0), path, obs, lidar_override=all_zero)
        assert all(math.isfinite(x) for x in c1 + c2)
        assert V_MIN <= c1[0] <= V_MAX and V_MIN <= c2[0] <= V_MAX

