"""动态移动障碍物（恒速/往返行人）离线单元测试。"""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

SRC_DIR = pathlib.Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynamic_obstacles import (  # noqa: E402
    DynamicObstacle,
    DynamicObstacleEnv,
    build_dynamic_scenarios,
    make_line_path,
)


class TestDynamicObstacleValidation:
    """参数合法性边界校验测试。"""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"obs_id": "", "mode": "ping_pong", "end": (1.0, 0.0)},
            {"obs_id": "p", "mode": "invalid_mode", "end": (1.0, 0.0)},
            {"obs_id": "p", "mode": "ping_pong", "end": None},
            {"obs_id": "p", "mode": "ping_pong", "end": (1.0, 0.0), "radius": 0.0},
            {"obs_id": "p", "mode": "ping_pong", "end": (1.0, 0.0), "radius": -0.1},
            {"obs_id": "p", "mode": "ping_pong", "end": (1.0, 0.0), "speed": -0.5},
            {"obs_id": "p", "mode": "ping_pong", "end": (1.0, 0.0), "dwell_s": -0.1},
            {"obs_id": "p", "mode": "ping_pong", "end": (float("nan"), 0.0)},
            {"obs_id": "p", "mode": "constant_velocity", "velocity": (float("inf"), 0.0)},
            {"obs_id": "p", "mode": "constant_velocity", "bounds": (1.0, 0.0, -1.0, 1.0)},
            {"obs_id": "p", "mode": "constant_velocity", "bounds": (-1.0, 1.0, 2.0, 2.0)},
            {"obs_id": "p", "mode": "constant_velocity", "phase_offset_s": float("nan")},
        ],
    )
    def test_invalid_obstacle_config_raises(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            DynamicObstacle(**kwargs)

    def test_state_at_rejects_non_finite_time(self) -> None:
        obs = DynamicObstacle(obs_id="p1", mode="ping_pong", start=(0.0, 0.0), end=(1.0, 0.0), speed=0.5)
        with pytest.raises(ValueError):
            obs.state_at(float("nan"))
        with pytest.raises(ValueError):
            obs.state_at(float("inf"))


class TestPingPongObstacle:
    """往返行人运动学、驻留停顿与周期性验证。"""

    def test_forward_and_backward_motion_exact(self) -> None:
        obs = DynamicObstacle(
            obs_id="pp",
            mode="ping_pong",
            start=(0.0, -1.0),
            end=(0.0, 1.0),
            speed=0.5,
            radius=0.22,
        )
        # 单程 2.0m / 0.5m/s = 4.0s，整周期 8.0s
        x0, y0, vx0, vy0 = obs.state_at(0.0)
        assert (x0, y0, vx0, vy0) == pytest.approx((0.0, -1.0, 0.0, 0.5))

        x2, y2, vx2, vy2 = obs.state_at(2.0)
        assert (x2, y2, vx2, vy2) == pytest.approx((0.0, 0.0, 0.0, 0.5))

        x4, y4, vx4, vy4 = obs.state_at(4.0)
        assert (x4, y4, vx4, vy4) == pytest.approx((0.0, 1.0, 0.0, -0.5))

        x6, y6, vx6, vy6 = obs.state_at(6.0)
        assert (x6, y6, vx6, vy6) == pytest.approx((0.0, 0.0, 0.0, -0.5))

        # 一个完整周期后严格回到起点
        assert obs.state_at(8.0) == pytest.approx(obs.state_at(0.0), abs=1e-6)

    def test_dwell_and_phase_offset(self) -> None:
        obs = DynamicObstacle(
            obs_id="pp_dwell",
            mode="ping_pong",
            start=(0.0, 0.0),
            end=(1.0, 0.0),
            speed=1.0,
            dwell_s=0.5,
            phase_offset_s=0.0,
        )
        # 单程 1s + 停留 0.5s，半周期 1.5s
        x, y, vx, vy = obs.state_at(1.25)
        assert (x, y, vx, vy) == pytest.approx((1.0, 0.0, 0.0, 0.0))

        x2, y2, vx2, vy2 = obs.state_at(2.0)
        assert (x2, y2, vx2, vy2) == pytest.approx((0.5, 0.0, -1.0, 0.0))

        # 相位偏移等效于提前查询
        obs_ph = DynamicObstacle(
            obs_id="pp_ph",
            mode="ping_pong",
            start=(0.0, 0.0),
            end=(1.0, 0.0),
            speed=1.0,
            dwell_s=0.5,
            phase_offset_s=0.75,
        )
        assert obs_ph.state_at(0.5) == pytest.approx(obs.state_at(1.25))

    def test_zero_speed_or_degenerate_segment_stays_put(self) -> None:
        obs = DynamicObstacle(obs_id="still", mode="ping_pong", start=(1.2, -0.4), end=(1.2, -0.4), speed=0.6)
        assert obs.state_at(5.0) == pytest.approx((1.2, -0.4, 0.0, 0.0))
        obs_zero = DynamicObstacle(obs_id="zero", mode="ping_pong", start=(0.0, 0.0), end=(2.0, 0.0), speed=0.0)
        assert obs_zero.state_at(3.0) == pytest.approx((0.0, 0.0, 0.0, 0.0))


class TestConstantVelocityObstacle:
    """恒速行人直线运动、弹性反弹与因果外推验证。"""

    def test_linear_unbounded_motion(self) -> None:
        obs = DynamicObstacle(
            obs_id="cv",
            mode="constant_velocity",
            start=(-1.0, 0.5),
            velocity=(0.4, -0.2),
            bounce=False,
            bounds=None,
        )
        assert obs.state_at(2.5) == pytest.approx((0.0, 0.0, 0.4, -0.2))
        assert obs.circle_at(2.5) == pytest.approx((0.0, 0.0, 0.22))
        assert obs.dynamic_tuple_at(2.5) == pytest.approx((0.0, 0.0, 0.22, 0.4, -0.2))

    def test_bounce_keeps_obstacle_inside_bounds(self) -> None:
        obs = DynamicObstacle(
            obs_id="cv_b",
            mode="constant_velocity",
            start=(0.0, 0.0),
            velocity=(1.0, -0.8),
            radius=0.20,
            bounds=(-1.0, 1.0, -1.0, 1.0),
            bounce=True,
        )
        for k in range(200):
            t = k * 0.07
            x, y, vx, vy = obs.state_at(t)
            assert -0.80 - 1e-6 <= x <= 0.80 + 1e-6
            assert -0.80 - 1e-6 <= y <= 0.80 + 1e-6
            assert math.isclose(abs(vx), 1.0, abs_tol=1e-6)
            assert math.isclose(abs(vy), 0.8, abs_tol=1e-6)

    def test_causal_constant_velocity_prediction(self) -> None:
        obs = DynamicObstacle(
            obs_id="cv_pred",
            mode="ping_pong",
            start=(0.0, 0.0),
            end=(1.0, 0.0),
            speed=0.5,
        )
        # 在 t0=1.0 瞬时速度为 (+0.5, 0)，因果外推 4 步（dt=0.5）不应偷看到折返
        preds = obs.predict_constant_velocity(t0=1.0, dt=0.5, steps=4)
        assert len(preds) == 4
        assert preds[0] == pytest.approx((0.75, 0.0))
        assert preds[3] == pytest.approx((1.50, 0.0))
        with pytest.raises(ValueError):
            obs.predict_constant_velocity(0.0, -0.1, 3)


class TestDynamicEnvAndScenarios:
    """环境组合与 8 个基准场景结构测试。"""

    def test_env_combines_static_and_dynamic_formats(self) -> None:
        wall = (-4.0, 4.0, 4.0, 4.1)
        ped = DynamicObstacle(obs_id="p", mode="constant_velocity", start=(1.0, 0.0), velocity=(-0.2, 0.0), bounce=False, bounds=None)
        env = DynamicObstacleEnv(static_obstacles=[wall], dynamic_obstacles=[ped])
        obs3 = env.obstacles_at(1.0)
        obs5 = env.planning_obstacles_at(1.0)
        assert len(obs3) == 2 and len(obs3[1]) == 3
        assert len(obs5) == 2 and len(obs5[1]) == 5
        assert obs5[1][0] == pytest.approx(0.8)
        assert obs5[1][3] == pytest.approx(-0.2)

    def test_default_dynamic_scenarios_valid(self) -> None:
        scenarios = build_dynamic_scenarios()
        assert len(scenarios) == 8
        names = {sc.name for sc in scenarios}
        assert len(names) == 8
        for sc in scenarios:
            assert len(sc.path) >= 2
            assert sc.description and sc.description_en
            assert len(sc.dynamic_states_at(0.0)) >= 1
            assert len(sc.planning_obstacles_at(0.0)) > len(sc.static_obstacles)

    def test_make_line_path_endpoints(self) -> None:
        pts = make_line_path((0.0, 0.0), (1.0, 0.0), spacing=0.25)
        assert pts[0] == pytest.approx((0.0, 0.0))
        assert pts[-1] == pytest.approx((1.0, 0.0))
        assert len(pts) == 5
