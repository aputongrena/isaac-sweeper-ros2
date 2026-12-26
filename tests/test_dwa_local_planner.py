"""DWA 局部规划控制器与对比基准脚本的离线单元测试。"""

from __future__ import annotations

import ast
import math
import pathlib
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark_planners import _step_diff_drive, run_benchmark  # noqa: E402
from dwa_local_planner import Costmap2D, DWAConfig, DWALocalPlanner  # noqa: E402


def _simulate_closed_loop(
    planner: DWALocalPlanner,
    start: tuple[float, float, float],
    path: list[tuple[float, float]],
    obstacles_fn,
    max_steps: int = 200,
    dt: float = 0.10,
) -> tuple[bool, float, tuple[float, float, float], list[float]]:
    """辅助闭环仿真，返回 (reached, min_clearance, final_pose, speed_history)。"""
    pose = start
    vel = (0.0, 0.0)
    gx, gy = path[-1]
    min_clr = math.inf
    speeds: list[float] = []

    for step in range(max_steps):
        obs = obstacles_fn(step * dt)
        for item in obs:
            if len(item) == 2:
                d = math.hypot(pose[0] - item[0], pose[1] - item[1]) - planner.cfg.robot_radius
            elif len(item) == 3:
                d = (
                    math.hypot(pose[0] - item[0], pose[1] - item[1])
                    - item[2]
                    - planner.cfg.robot_radius
                )
            else:
                x0, x1, y0, y1 = item
                dx = max(x0 - pose[0], 0.0, pose[0] - x1)
                dy = max(y0 - pose[1], 0.0, pose[1] - y1)
                d = math.hypot(dx, dy) - planner.cfg.robot_radius
            if d < min_clr:
                min_clr = d

        if math.hypot(gx - pose[0], gy - pose[1]) <= planner.cfg.goal_tolerance:
            return True, min_clr, pose, speeds

        cmd = planner.compute_cmd(pose, vel, path, obs)
        pose, vel = _step_diff_drive(pose, vel, cmd, dt=dt)
        speeds.append(vel[0])

    reached = math.hypot(gx - pose[0], gy - pose[1]) <= planner.cfg.goal_tolerance
    return reached, min_clr, pose, speeds


class TestZeroHeavyDependencies:
    """确认 src/dwa_local_planner.py 零外部重依赖。"""

    def test_only_stdlib_imports(self) -> None:
        source = (SRC_DIR / "dwa_local_planner.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported <= {"__future__", "dataclasses", "math", "typing"}


class TestDynamicWindow:
    """动态窗口速度与加减速度边界测试。"""

    def test_window_from_rest_respects_accel_limits(self) -> None:
        cfg = DWAConfig(v_max=0.70, v_min=0.0, w_max=1.10, max_accel_v=1.0, max_decel_v=1.5, max_accel_w=2.0, dt=0.10)
        planner = DWALocalPlanner(cfg)
        v_lo, v_hi, w_lo, w_hi = planner.compute_dynamic_window(0.0, 0.0)
        assert math.isclose(v_lo, 0.0, abs_tol=1e-9)
        assert math.isclose(v_hi, 0.10, abs_tol=1e-9)
        assert math.isclose(w_lo, -0.20, abs_tol=1e-9)
        assert math.isclose(w_hi, 0.20, abs_tol=1e-9)

    def test_window_near_max_speed_clamps_to_hardware_limits(self) -> None:
        cfg = DWAConfig(v_max=0.70, v_min=0.0, w_max=1.10, max_accel_v=1.0, max_decel_v=1.5, max_accel_w=2.5, dt=0.10)
        planner = DWALocalPlanner(cfg)
        v_lo, v_hi, w_lo, w_hi = planner.compute_dynamic_window(0.68, 1.05)
        assert math.isclose(v_lo, 0.53, abs_tol=1e-9)
        assert math.isclose(v_hi, 0.70, abs_tol=1e-9)
        assert math.isclose(w_lo, 0.80, abs_tol=1e-9)
        assert math.isclose(w_hi, 1.10, abs_tol=1e-9)

    def test_window_clamps_overspeed_input_safely(self) -> None:
        planner = DWALocalPlanner()
        v_lo, v_hi, w_lo, w_hi = planner.compute_dynamic_window(9.9, -9.9)
        assert planner.cfg.v_min <= v_lo <= v_hi <= planner.cfg.v_max
        assert -planner.cfg.w_max <= w_lo <= w_hi <= planner.cfg.w_max

    def test_compute_cmd_output_stays_within_dynamic_window(self) -> None:
        planner = DWALocalPlanner()
        vel = (0.30, 0.10)
        v_lo, v_hi, w_lo, w_hi = planner.compute_dynamic_window(*vel)
        v_cmd, w_cmd = planner.compute_cmd(
            pose=(0.0, 0.0, 0.0),
            vel=vel,
            path=[(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)],
            obstacles=[],
        )
        assert v_lo - 1e-9 <= v_cmd <= v_hi + 1e-9
        assert w_lo - 1e-9 <= w_cmd <= w_hi + 1e-9
        assert planner.last_status == "TRACKING"


class TestRolloutAndScoring:
    """前向轨迹 Rollout 与三项标准评价代价测试。"""

    def test_rollout_straight_line_matches_analytic_solution(self) -> None:
        planner = DWALocalPlanner(DWAConfig(sim_dt=0.1, predict_time=1.0))
        traj = planner.rollout_trajectory((1.0, 2.0, 0.0), v=0.5, w=0.0)
        assert len(traj) == 11
        ex, ey, eyaw = traj[-1]
        assert math.isclose(ex, 1.5, abs_tol=1e-9)
        assert math.isclose(ey, 2.0, abs_tol=1e-9)
        assert math.isclose(eyaw, 0.0, abs_tol=1e-9)

    def test_rollout_arc_direction(self) -> None:
        planner = DWALocalPlanner(DWAConfig(sim_dt=0.1, predict_time=1.0))
        traj_left = planner.rollout_trajectory((0.0, 0.0, 0.0), v=0.4, w=0.5)
        traj_right = planner.rollout_trajectory((0.0, 0.0, 0.0), v=0.4, w=-0.5)
        assert traj_left[-1][1] > 0.0 and traj_left[-1][2] > 0.0
        assert traj_right[-1][1] < 0.0 and traj_right[-1][2] < 0.0

    def test_three_cost_terms_monotonic(self) -> None:
        planner = DWALocalPlanner()
        target = (2.0, 0.0)
        traj_aligned = [(0.0, 0.0, 0.0), (0.6, 0.0, 0.0)]
        traj_deviated = [(0.0, 0.0, 0.0), (0.0, 0.6, math.pi / 2)]

        # 朝向/路径对齐代价
        s_align = planner.score_trajectory(traj_aligned, 0.5, target, 2.0, 0.7, 0.8)
        s_dev = planner.score_trajectory(traj_deviated, 0.5, target, 2.0, 0.7, 0.8)
        assert s_align.heading_cost < s_dev.heading_cost

        # 障碍物距离代价（距离越近/软代价越高 -> 代价越高）
        s_far = planner.score_trajectory(traj_aligned, 0.5, target, 2.0, 0.7, 0.9)
        s_near = planner.score_trajectory(traj_aligned, 0.5, target, 2.0, 0.7, 0.15)
        s_soft = planner.score_trajectory(traj_aligned, 0.5, target, 2.0, 0.7, 0.9, max_soft_norm=0.9)
        assert s_far.clearance_cost < s_near.clearance_cost
        assert s_far.clearance_cost < s_soft.clearance_cost

        # 速度收益代价（巡航时越接近 v_max 代价越低）
        s_fast = planner.score_trajectory(traj_aligned, 0.7, target, 2.0, 0.7, 0.8)
        s_slow = planner.score_trajectory(traj_aligned, 0.2, target, 2.0, 0.7, 0.8)
        assert s_fast.velocity_cost < s_slow.velocity_cost


class TestCostmapIntegration:
    """2D 占据栅格与膨胀代价图接口对齐测试。"""

    def test_costmap_coords_align_with_nav_planner(self) -> None:
        grid = [[0 for _ in range(160)] for _ in range(160)]
        cm = Costmap2D(grid, origin_x=-4.0, origin_y=-4.0, resolution=0.05)
        assert cm.world_to_cell(0.0, 0.0) == (80, 80)
        assert cm.world_to_cell(-4.02, 0.0) is None
        assert cm.world_to_cell(4.0, 0.0) is None
        wx, wy = cm.cell_to_world(80, 80)
        assert math.isclose(wx, 0.025, abs_tol=1e-9)
        assert math.isclose(wy, 0.025, abs_tol=1e-9)
        assert cm.is_lethal(-4.5, 0.0) is True

    def test_avoids_lethal_numpy_costmap_via_obstacles_arg(self) -> None:
        # 160x160 膨胀代价图：在 (0.8, 0.0) 附近放入致死格与软代价带
        cost = np.zeros((160, 160), dtype=np.int8)
        for j in range(160):
            for i in range(160):
                wx = -4.0 + (i + 0.5) * 0.05
                wy = -4.0 + (j + 0.5) * 0.05
                d = math.hypot(wx - 0.80, wy - 0.0)
                if d <= 0.20:
                    cost[j, i] = 100
                elif d <= 0.40:
                    cost[j, i] = int(100 * (0.40 - d) / 0.20)
        cm = Costmap2D(cost)
        extracted = cm.extract_obstacles(0.0, 0.0, max_range=1.5)
        assert len(extracted) > 0

        planner = DWALocalPlanner()
        # 直接将 Costmap2D 作为第 4 个参数 obstacles 传入
        v, w = planner.compute_cmd(
            pose=(0.0, 0.0, 0.0),
            vel=(0.35, 0.0),
            path=[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
            obstacles=cm,
        )
        assert planner.last_status == "TRACKING"
        assert v >= 0.0
        # 直行必撞致死块，必须产生明显转向避让角速度
        assert abs(w) > 0.05
        assert all(not cm.is_lethal(px, py) for px, py, _ in planner.last_trajectory[1:])


class TestObstacleAvoidance:
    """零碰撞绕障闭环测试。"""

    def test_zero_collision_around_static_circle(self) -> None:
        planner = DWALocalPlanner()
        path = [(0.25 * k, 0.0) for k in range(13)]
        obs = [(1.55, 0.0, 0.25)]
        reached, min_clr, _, _ = _simulate_closed_loop(
            planner, (0.0, 0.0, 0.0), path, lambda _t: obs
        )
        assert reached is True
        assert min_clr > 0.0

    def test_zero_collision_around_aabb_box(self) -> None:
        planner = DWALocalPlanner()
        path = [(0.25 * k, 0.0) for k in range(13)]
        obs = [(1.25, 1.85, -0.22, 0.22)]
        reached, min_clr, _, _ = _simulate_closed_loop(
            planner, (0.0, 0.0, 0.0), path, lambda _t: obs
        )
        assert reached is True
        assert min_clr > 0.0

    def test_zero_collision_dynamic_crossing_obstacle(self) -> None:
        planner = DWALocalPlanner()
        path = [(0.25 * k, 0.0) for k in range(14)]

        def dyn_obs(t: float):
            phase = t % 6.0
            y = -0.95 + 0.63 * phase if phase <= 3.0 else 0.94 - 0.63 * (phase - 3.0)
            return [(1.70, y, 0.22)]

        reached, min_clr, _, _ = _simulate_closed_loop(
            planner, (0.0, 0.0, 0.0), path, dyn_obs, max_steps=220
        )
        assert reached is True
        assert min_clr > 0.0


class TestDeadEndAndEmergencyStop:
    """死胡同安全停车与急停兜底测试。"""

    def test_dead_end_high_speed_triggers_emergency_stop(self) -> None:
        planner = DWALocalPlanner()
        # 前、左、右三面墙紧逼形成死胡同；当前高速 0.6 m/s 时窗口内所有前向轨迹均撞墙
        dead_end_walls = [
            (0.45, 0.55, -0.60, 0.60),   # 前墙
            (-0.60, 0.55, 0.30, 0.45),   # 左墙
            (-0.60, 0.55, -0.45, -0.30), # 右墙
        ]
        v, w = planner.compute_cmd(
            pose=(0.0, 0.0, 0.0),
            vel=(0.60, 0.0),
            path=[(0.0, 0.0), (1.5, 0.0)],
            obstacles=dead_end_walls,
        )
        assert (v, w) == (0.0, 0.0)
        assert planner.last_status == "EMERGENCY_STOP"

    def test_enclosed_box_emergency_stops(self) -> None:
        planner = DWALocalPlanner()
        # 四周墙体已侵入机器人安全裕度内
        cage = [
            (0.18, 0.28, -0.5, 0.5),
            (-0.28, -0.18, -0.5, 0.5),
            (-0.5, 0.5, 0.18, 0.28),
            (-0.5, 0.5, -0.28, -0.18),
        ]
        v, w = planner.compute_cmd(
            pose=(0.0, 0.0, 0.0),
            vel=(0.0, 0.0),
            path=[(0.0, 0.0), (2.0, 0.0)],
            obstacles=cage,
        )
        assert (v, w) == (0.0, 0.0)
        assert planner.last_status == "EMERGENCY_STOP"

    def test_dead_end_stationary_never_hits_wall(self) -> None:
        planner = DWALocalPlanner()
        dead_end = [
            (0.48, 0.58, -0.60, 0.60),
            (-0.60, 0.58, 0.32, 0.45),
            (-0.60, 0.58, -0.45, -0.32),
        ]
        reached, min_clr, pose, _ = _simulate_closed_loop(
            planner, (0.0, 0.0, 0.0), [(0.0, 0.0), (2.0, 0.0)], lambda _t: dead_end, max_steps=40
        )
        assert reached is False
        assert min_clr > 0.0
        assert pose[0] < 0.30


class TestGoalDecelerationAndStop:
    """目标点减速停靠与大偏角转向测试。"""

    def test_within_goal_tolerance_stops_immediately(self) -> None:
        planner = DWALocalPlanner()
        v, w = planner.compute_cmd(
            pose=(1.0, 0.0, 0.0),
            vel=(0.4, 0.0),
            path=[(0.0, 0.0), (1.15, 0.0)],
            obstacles=[],
        )
        assert (v, w) == (0.0, 0.0)
        assert planner.last_status == "GOAL_REACHED"

    def test_decelerates_when_entering_slow_down_zone(self) -> None:
        planner = DWALocalPlanner(DWAConfig(goal_tolerance=0.10, slow_down_dist=0.90))
        v_far, _ = planner.compute_cmd(
            pose=(0.0, 0.0, 0.0),
            vel=(0.65, 0.0),
            path=[(0.0, 0.0), (2.5, 0.0)],
            obstacles=[],
        )
        v_near, _ = planner.compute_cmd(
            pose=(0.0, 0.0, 0.0),
            vel=(0.65, 0.0),
            path=[(0.0, 0.0), (0.35, 0.0)],
            obstacles=[],
        )
        assert v_near < v_far
        assert v_near >= 0.0

    def test_closed_loop_approach_decelerates_and_docks(self) -> None:
        planner = DWALocalPlanner(DWAConfig(goal_tolerance=0.12, slow_down_dist=0.85))
        path = [(0.20 * k, 0.0) for k in range(11)]
        reached, _, final_pose, speeds = _simulate_closed_loop(
            planner, (0.0, 0.0, 0.0), path, lambda _t: [], max_steps=120
        )
        assert reached is True
        assert math.hypot(final_pose[0] - 2.0, final_pose[1]) <= 0.12
        # 末段速度应明显低于中段巡航峰值
        assert max(speeds) > 0.55
        assert speeds[-1] < max(speeds) * 0.65

    def test_goal_behind_turns_in_place_and_reaches(self) -> None:
        planner = DWALocalPlanner()
        path = [(-0.25 * k, 0.0) for k in range(7)]
        v0, w0 = planner.compute_cmd((0.0, 0.0, 0.0), (0.0, 0.0), path, [])
        assert math.isclose(v0, 0.0, abs_tol=1e-9)
        assert abs(w0) > 0.05

        reached, _, _, _ = _simulate_closed_loop(
            planner, (0.0, 0.0, 0.0), path, lambda _t: [], max_steps=160
        )
        assert reached is True


class TestRobustnessAndFallbacks:
    """极端 NaN / Inf / 空障碍输入兜底测试。"""

    @pytest.mark.parametrize(
        ("pose", "vel", "path"),
        [
            (None, (0.0, 0.0), [(1.0, 0.0)]),
            ((float("nan"), 0.0, 0.0), (0.0, 0.0), [(1.0, 0.0)]),
            ((0.0, float("inf"), 0.0), (0.0, 0.0), [(1.0, 0.0)]),
            ((0.0, 0.0), (0.0, 0.0), [(1.0, 0.0)]),
            ((0.0, 0.0, 0.0), None, [(1.0, 0.0)]),
            ((0.0, 0.0, 0.0), (float("nan"), 0.0), [(1.0, 0.0)]),
            ((0.0, 0.0, 0.0), (0.0, float("-inf")), [(1.0, 0.0)]),
            ((0.0, 0.0, 0.0), (0.0, 0.0), None),
            ((0.0, 0.0, 0.0), (0.0, 0.0), []),
            ((0.0, 0.0, 0.0), (0.0, 0.0), [(float("nan"), 0.0), (float("inf"), 1.0)]),
        ],
    )
    def test_invalid_inputs_return_zero_safely(self, pose, vel, path) -> None:
        planner = DWALocalPlanner()
        v, w = planner.compute_cmd(pose, vel, path, [])
        assert (v, w) == (0.0, 0.0)

    def test_none_empty_and_dirty_obstacles_handled_gracefully(self) -> None:
        planner = DWALocalPlanner()
        path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        for obs in (
            None,
            [],
            [(float("nan"), 0.0), (1.0, float("inf"), 0.2), (0.0,), (1.0, 2.0, 3.0, 4.0, 5.0)],
        ):
            v, w = planner.compute_cmd((0.0, 0.0, 0.0), (0.2, 0.0), path, obs)
            assert math.isfinite(v) and math.isfinite(w)
            assert v > 0.0
            assert planner.last_status == "TRACKING"

    def test_partial_nan_waypoints_filtered_automatically(self) -> None:
        planner = DWALocalPlanner()
        path = [(float("nan"), 0.0), (0.0, 0.0), (1.0, float("inf")), (2.0, 0.0)]
        v, w = planner.compute_cmd((0.0, 0.0, 0.0), (0.2, 0.0), path, [])
        assert planner.last_status == "TRACKING"
        assert v > 0.0 and math.isfinite(w)


class TestBenchmarkScript:
    """对比基准脚本离线冒烟测试。"""

    def test_benchmark_runs_and_returns_valid_metrics(self) -> None:
        results, summaries = run_benchmark()
        assert len(results) == 12  # 6 个场景 x 2 个规划器
        assert {s["planner"] for s in summaries} == {"Pure Pursuit", "DWA"}
        for s in summaries:
            assert 0.0 <= s["arrival_rate_pct"] <= 100.0
            assert math.isfinite(s["avg_time_ms"]) and s["avg_time_ms"] >= 0.0
            assert math.isfinite(s["smoothness_rad_s2"]) and s["smoothness_rad_s2"] >= 0.0
