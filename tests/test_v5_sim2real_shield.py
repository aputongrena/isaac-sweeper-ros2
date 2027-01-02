"""v5 平滑 Sim-to-Real PPO 与 2D CBF/TTC 安全护盾离线单元测试（零 PyTorch 硬依赖）。"""

from __future__ import annotations

from collections import deque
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
    DEFAULT_WEIGHTS_PATH as V4_WEIGHTS_PATH,
    MAX_LIDAR_RANGE,
    MAX_WEIGHTS_BYTES,
    N_RAYS,
    RLPPOPolicy,
    V_MAX,
    V_MIN,
    W_MAX,
    build_observation_np,
    map_raw_action_to_cmd_np,
)
from safety_shield import SafetyShield, SafetyShieldConfig, ShieldedPolicy  # noqa: E402

V5_WEIGHTS_PATH = SRC_DIR / "rl_ppo_weights_v5.npz"


def _step_unicycle(
    pose: tuple[float, float, float],
    vel: tuple[float, float],
    cmd: tuple[float, float],
    dt: float = 0.10,
    v_gain: float = 1.0,
    w_gain: float = 1.0,
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    cur_v, cur_w = vel
    nv = max(V_MIN, min(V_MAX, max(cur_v - 1.50 * dt, min(cur_v + 1.00 * dt, cmd[0]))))
    nw = max(-W_MAX, min(W_MAX, max(cur_w - 2.20 * dt, min(cur_w + 2.20 * dt, cmd[1]))))
    ev = max(0.0, min(V_MAX * 1.15, nv * v_gain))
    ew = max(-W_MAX * 1.15, min(W_MAX * 1.15, nw * w_gain))
    x, y, yaw = pose
    if abs(ew) < 1e-6:
        nx = x + ev * math.cos(yaw) * dt
        ny = y + ev * math.sin(yaw) * dt
        nyaw = yaw
    else:
        r = ev / ew
        nyaw = yaw + ew * dt
        nx = x + r * (math.sin(nyaw) - math.sin(yaw))
        ny = y + r * (math.cos(yaw) - math.cos(nyaw))
        nyaw = math.atan2(math.sin(nyaw), math.cos(nyaw))
    return (nx, ny, nyaw), (nv, nw)


def _run_scenario_closed_loop(policy: object, sc: object) -> tuple[bool, bool, float, float]:
    if hasattr(policy, "reset"):
        policy.reset()
    pose = sc.start
    vel = (0.0, 0.0)
    gx, gy = sc.path[-1]
    dt = 0.10
    min_clr = math.inf
    collided = False
    reached = False
    w_jerk = 0.0
    steps = 0
    for step in range(sc.max_steps):
        obs = sc.planning_obstacles_at(step * dt)
        for item in obs:
            if len(item) == 3 or len(item) == 5:
                d = math.hypot(pose[0] - item[0], pose[1] - item[1]) - item[2] - 0.17
                min_clr = min(min_clr, d)
            elif len(item) == 4:
                dx = max(item[0] - pose[0], 0.0, pose[0] - item[1])
                dy = max(item[2] - pose[1], 0.0, pose[1] - item[3])
                min_clr = min(min_clr, math.hypot(dx, dy) - 0.17)
        if min_clr <= 0.0:
            collided = True
        if math.hypot(gx - pose[0], gy - pose[1]) <= 0.28:
            reached = True
            break
        cmd = policy.compute_cmd(pose, vel, sc.path, obs)
        assert math.isfinite(cmd[0]) and math.isfinite(cmd[1])
        prev_w = vel[1]
        pose, vel = _step_unicycle(pose, vel, cmd, dt)
        w_jerk += abs(vel[1] - prev_w) / dt
        steps += 1
    return reached, collided, min_clr, w_jerk / max(1, steps)


class TestV5WeightsAndShieldConfig:
    """v5 权重体积、v4 向后兼容性与安全护盾配置校验。"""

    def test_v5_weights_exist_and_under_500kb(self) -> None:
        assert V5_WEIGHTS_PATH.exists(), f"缺少导出的 v5 轻量化权重：{V5_WEIGHTS_PATH}"
        size = V5_WEIGHTS_PATH.stat().st_size
        assert 0 < size < MAX_WEIGHTS_BYTES, f"v5 权重体积 {size} B 超出 < 500 KB 红线"
        pol = RLPPOPolicy(V5_WEIGHTS_PATH)
        assert pol.weights_bytes == size

    def test_v4_weights_backward_compatible(self) -> None:
        assert V4_WEIGHTS_PATH.exists()
        pol4 = RLPPOPolicy(V4_WEIGHTS_PATH)
        assert 0 < pol4.weights_bytes < MAX_WEIGHTS_BYTES
        cmd = pol4.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), [(0.0, 0.0), (2.0, 0.0)], [])
        assert V_MIN <= cmd[0] <= V_MAX and -W_MAX <= cmd[1] <= W_MAX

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
            {"robot_radius": -0.05},
            {"d_safe_static": -0.01},
            {"d_safe_dynamic": -0.01},
            {"d_emergency": -0.01},
            {"cbf_alpha": 0.0},
            {"ttc_threshold_s": 2.0, "ttc_horizon_s": 1.0},
            {"num_candidate_w": 2},
            {"speed_scales": ()},
            {"speed_scales": (1.2,)},
            {"v_max": float("nan")},
            {"sensor_range_m": 0.0},
        ],
    )
    def test_invalid_shield_config_raises(self, bad_kwargs: dict) -> None:
        with pytest.raises(ValueError):
            SafetyShield(SafetyShieldConfig(**bad_kwargs))


class TestSafetyShieldBehavior:
    """安全护盾放行、触发、紧急制动、边界约束与统计准确性测试。"""

    def test_empty_obstacles_pass_through(self) -> None:
        shield = SafetyShield()
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.4, 0.1), (0.45, 0.15), [])
        assert out == pytest.approx((0.45, 0.15), abs=1e-6)
        assert shield.last_intervened is False
        assert shield.last_status == "PASS_CLEAR"
        assert shield.intervention_rate_pct == 0.0

    def test_far_obstacles_pass_through(self) -> None:
        shield = SafetyShield()
        far_box = (10.0, 12.0, -1.0, 1.0)
        far_ped = (8.0, 0.0, 0.22, 0.0, 0.0)
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.5, 0.0), (0.5, 0.0), [far_box, far_ped])
        assert out == pytest.approx((0.5, 0.0), abs=1e-6)
        assert shield.last_intervened is False
        assert shield.last_status == "PASS_CLEAR"

    def test_static_wall_head_on_triggers_shield(self) -> None:
        shield = SafetyShield()
        wall = (0.55, 0.70, -2.0, 2.0)  # 正前方表面净距 0.55 - 0.17 = 0.38 m
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.65, 0.0), (0.70, 0.0), [wall])
        assert shield.last_intervened is True
        assert out[0] < 0.70 or abs(out[1]) > 0.05
        assert shield.last_status in ("SHIELD_STEER_SLOW", "SHIELD_BRAKE", "SHIELD_EMERGENCY")

    def test_static_box_lateral_safe_pass_no_false_trigger(self) -> None:
        shield = SafetyShield()
        # 机器人沿 +X 直行，静态盒在左侧 y=[0.7, 1.5]，横向表面净距 0.7 - 0.17 = 0.53 m
        side_box = (-1.0, 2.0, 0.70, 1.50)
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.50, 0.0), (0.55, 0.0), [side_box])
        assert shield.last_intervened is False
        assert out == pytest.approx((0.55, 0.0), abs=1e-6)
        assert shield.last_status == "PASS_SAFE"

    def test_dynamic_head_on_pedestrian_triggers_and_improves_clearance(self) -> None:
        shield = SafetyShield()
        ped = (1.15, 0.0, 0.22, -0.55, 0.0)  # 正面高速迎面行人
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.60, 0.0), (0.65, 0.0), [ped])
        assert shield.last_intervened is True
        assert shield.last_min_pred_clearance > -0.5
        assert out[0] < 0.65 or abs(out[1]) > 0.05

    def test_dynamic_pedestrian_walking_away_no_false_brake(self) -> None:
        shield = SafetyShield()
        # 行人在前方 1.5 m 处且以 0.75 m/s 同向远离，无碰撞风险
        ped = (1.50, 0.0, 0.22, 0.75, 0.0)
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.45, 0.0), (0.50, 0.0), [ped])
        assert shield.last_intervened is False
        assert out == pytest.approx((0.50, 0.0), abs=1e-6)

    def test_emergency_close_range_brakes_within_decel_limit(self) -> None:
        shield = SafetyShield()
        cfg = shield.cfg
        # 紧贴正前方 0.02 m 障碍表面（box x0=0.19, r_bot=0.17）
        obs = [(0.19, 0.50, -0.50, 0.50)]
        cur_v, cur_w = 0.60, 0.0
        out = shield.filter_cmd((0.0, 0.0, 0.0), (cur_v, cur_w), (0.70, 0.0), obs)
        assert shield.last_intervened is True
        assert out[0] < cur_v
        assert out[0] >= max(cfg.v_min, cur_v - cfg.max_decel_v * cfg.dt) - 1e-6

    def test_static_circle_in_arc_triggers_shield(self) -> None:
        shield = SafetyShield()
        out = shield.filter_cmd((0.0, 0.0, 0.0), (0.50, 0.0), (0.55, 0.0), [(0.65, 0.0, 0.20)])
        assert shield.last_intervened is True
        assert out != pytest.approx((0.55, 0.0), abs=1e-4)

    def test_randomized_outputs_always_finite_and_within_limits(self) -> None:
        shield = SafetyShield()
        cfg = shield.cfg
        rng = np.random.default_rng(2027)
        walls = list(build_default_room_walls(4.0))
        for _ in range(200):
            pose = (
                float(rng.uniform(-3.6, 3.6)),
                float(rng.uniform(-3.6, 3.6)),
                float(rng.uniform(-math.pi, math.pi)),
            )
            vel = (
                float(rng.uniform(cfg.v_min, cfg.v_max)),
                float(rng.uniform(-cfg.w_max, cfg.w_max)),
            )
            nom = (
                float(rng.uniform(cfg.v_min, cfg.v_max)),
                float(rng.uniform(-cfg.w_max, cfg.w_max)),
            )
            peds = [
                (
                    float(rng.uniform(-3.5, 3.5)),
                    float(rng.uniform(-3.5, 3.5)),
                    float(rng.uniform(0.16, 0.28)),
                    float(rng.uniform(-0.7, 0.7)),
                    float(rng.uniform(-0.7, 0.7)),
                )
                for _ in range(3)
            ]
            v, w = shield.filter_cmd(pose, vel, nom, walls + peds)
            assert math.isfinite(v) and math.isfinite(w)
            assert cfg.v_min - 1e-6 <= v <= cfg.v_max + 1e-6
            assert -cfg.w_max - 1e-6 <= w <= cfg.w_max + 1e-6
            assert vel[0] - cfg.max_decel_v * cfg.dt - 1e-6 <= v <= vel[0] + cfg.max_accel_v * cfg.dt + 1e-6
            assert vel[1] - cfg.max_accel_w * cfg.dt - 1e-6 <= w <= vel[1] + cfg.max_accel_w * cfg.dt + 1e-6

    def test_intervention_rate_exact_accounting_and_reset(self) -> None:
        shield = SafetyShield()
        # 2 次放行 + 2 次介入 => 50.0%
        shield.filter_cmd((0.0, 0.0, 0.0), (0.4, 0.0), (0.4, 0.0), [])
        shield.filter_cmd((0.0, 0.0, 0.0), (0.4, 0.0), (0.4, 0.0), [(9.0, 9.0, 0.2)])
        shield.filter_cmd((0.0, 0.0, 0.0), (0.6, 0.0), (0.6, 0.0), [(0.45, 0.65, -1.0, 1.0)])
        shield.filter_cmd((0.0, 0.0, 0.0), (0.6, 0.0), (0.6, 0.0), [(0.9, 0.0, 0.22, -0.5, 0.0)])
        st = shield.get_stats()
        assert st["total_calls"] == 4
        assert st["intervened_calls"] == 2
        assert st["intervention_rate_pct"] == pytest.approx(50.0, abs=1e-3)

        shield.reset()
        assert shield.total_calls == 0
        assert shield.intervened_calls == 0
        assert shield.intervention_rate_pct == 0.0
        assert shield.last_status == "IDLE"

    def test_nan_and_malformed_inputs_safe_stop(self) -> None:
        shield = SafetyShield()
        assert shield.filter_cmd((float("nan"), 0.0, 0.0), (0.3, 0.0), (0.3, 0.0), []) == (0.0, 0.0)
        assert shield.last_status == "INVALID_INPUT"
        assert shield.filter_cmd((0.0, 0.0, 0.0), (float("inf"), 0.0), (0.3, 0.0), []) == (0.0, 0.0)
        assert shield.filter_cmd((0.0, 0.0, 0.0), (0.3, 0.0), (0.3, float("nan")), []) == (0.0, 0.0)
        assert shield.filter_cmd(None, (0.3, 0.0), (0.3, 0.0), []) == (0.0, 0.0)
        # 含非法障碍条目时安全忽略，不崩溃、不输出 NaN
        out = shield.filter_cmd(
            (0.0, 0.0, 0.0),
            (0.3, 0.0),
            (0.3, 0.0),
            [(float("nan"), 0.0, 0.2), "bad", None, (10.0, 10.0, 0.2)],
        )
        assert math.isfinite(out[0]) and math.isfinite(out[1])


class TestShieldedPolicyAndClosedLoop:
    """ShieldedPolicy 包装器、闭环避障、平滑度与扰动鲁棒性测试。"""

    def test_shielded_policy_goal_and_invalid_passthrough(self) -> None:
        wrapped = ShieldedPolicy(RLPPOPolicy(V5_WEIGHTS_PATH))
        path = [(0.0, 0.0), (1.0, 0.0)]
        assert wrapped.compute_cmd((0.95, 0.0, 0.0), (0.2, 0.0), path, []) == (0.0, 0.0)
        assert wrapped.last_status == "GOAL_REACHED"
        assert wrapped.get_stats()["total_calls"] == 0

        assert wrapped.compute_cmd((float("nan"), 0.0, 0.0), (0.0, 0.0), path, []) == (0.0, 0.0)
        assert wrapped.last_status == "INVALID_INPUT"
        assert wrapped.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), [], []) == (0.0, 0.0)
        assert wrapped.last_status == "EMPTY_PATH"

        wrapped.reset()
        assert wrapped.last_status == "IDLE"
        assert wrapped.intervention_rate_pct == 0.0

    @pytest.mark.parametrize("sc_name", ["ped_crossing_pingpong", "ped_headon_constvel", "crowd_weave_3ped"])
    def test_closed_loop_v5_plus_shield_collision_free(self, sc_name: str) -> None:
        scenarios = {sc.name: sc for sc in build_dynamic_scenarios()}
        sc = scenarios[sc_name]
        wrapped = ShieldedPolicy(RLPPOPolicy(V5_WEIGHTS_PATH))
        reached, collided, min_clr, _ = _run_scenario_closed_loop(wrapped, sc)
        assert collided is False, f"{sc_name} 碰撞：min_clr={min_clr:.4f}"
        assert reached is True, f"{sc_name} 未到达终点"
        assert min_clr > 0.0

    def test_v5_smoother_than_v4_on_dynamic_scenarios(self) -> None:
        scenarios = build_dynamic_scenarios()
        p4 = RLPPOPolicy(V4_WEIGHTS_PATH)
        p5 = RLPPOPolicy(V5_WEIGHTS_PATH)
        sm4 = [_run_scenario_closed_loop(p4, sc)[3] for sc in scenarios]
        sm5 = [_run_scenario_closed_loop(p5, sc)[3] for sc in scenarios]
        assert all(math.isfinite(x) for x in sm5)
        assert float(np.mean(sm5)) < float(np.mean(sm4)), (
            f"期望 v5 更平滑：v5={np.mean(sm5):.3f} vs v4={np.mean(sm4):.3f}"
        )

    def test_sim2real_perturbation_zero_nan_and_bounded(self) -> None:
        policy = RLPPOPolicy(V5_WEIGHTS_PATH)
        shield = SafetyShield()
        rng = np.random.default_rng(999)
        sc = build_dynamic_scenarios()[0]
        pose = sc.start
        vel = (0.0, 0.0)
        cmd_q: deque[tuple[float, float]] = deque([(0.0, 0.0), (0.0, 0.0)], maxlen=2)
        for step in range(120):
            obs_true = sc.planning_obstacles_at(step * 0.10)
            noisy_obs = []
            for item in obs_true:
                if len(item) == 5:
                    noisy_obs.append((
                        item[0], item[1], item[2],
                        item[3] + float(rng.normal(0.0, 0.04)),
                        item[4] + float(rng.normal(0.0, 0.04)),
                    ))
                else:
                    noisy_obs.append(item)
            obs, _, _, _ = build_observation_np(pose, vel, sc.path, obstacles=noisy_obs, cfg=policy.cfg)
            obs[:N_RAYS] = np.clip(
                obs[:N_RAYS] + rng.normal(0.0, 0.035 / MAX_LIDAR_RANGE, size=N_RAYS).astype(np.float32),
                0.0,
                1.0,
            )
            obs[:N_RAYS][rng.random(N_RAYS) < 0.10] = 1.0
            raw = policy.forward_raw(obs)
            assert np.all(np.isfinite(raw))
            nom = map_raw_action_to_cmd_np(raw, policy.cfg, cur_vel=vel)
            eff = shield.filter_cmd(pose, vel, nom, noisy_obs)
            assert math.isfinite(eff[0]) and math.isfinite(eff[1])
            assert V_MIN - 1e-6 <= eff[0] <= V_MAX + 1e-6
            assert -W_MAX - 1e-6 <= eff[1] <= W_MAX + 1e-6
            cmd_q.append(eff)
            pose, vel = _step_unicycle(pose, vel, cmd_q[0], 0.10, v_gain=1.12, w_gain=0.88)

    def test_v5_torch_numpy_parity_when_available(self) -> None:
        torch = pytest.importorskip("torch")
        policy = RLPPOPolicy(V5_WEIGHTS_PATH)
        path = [(0.25 * i, 0.0) for i in range(12)]
        obs_list = list(build_default_room_walls(4.0)) + [(1.5, 0.15, 0.22, -0.35, -0.10)]
        obs, _, _, _ = build_observation_np((0.0, 0.0, 0.0), (0.25, 0.0), path, obs_list)
        raw_np = policy.forward_raw(obs)
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        with torch.no_grad():
            x = torch.from_numpy(obs).to(dev)
            h0 = torch.tanh(x @ torch.from_numpy(policy.w0).to(dev).T + torch.from_numpy(policy.b0).to(dev))
            h1 = torch.tanh(h0 @ torch.from_numpy(policy.w1).to(dev).T + torch.from_numpy(policy.b1).to(dev))
            raw_th = (h1 @ torch.from_numpy(policy.w2).to(dev).T + torch.from_numpy(policy.b2).to(dev)).cpu().numpy()
        assert np.max(np.abs(raw_np - raw_th)) < 1e-5
