"""nav_planner_node.py 纯算法离线单元测试（无需 Isaac Sim / GPU / ROS2）。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from _loader import load_nav_planner


@pytest.fixture()
def planner() -> SimpleNamespace:
    """为每个测试用例提供全新隔离的导航规划器命名空间。"""
    return load_nav_planner()


def _make_scan(
    ranges: list[float],
    angle_min: float = -math.pi / 4,
    angle_increment: float = math.pi / 4,
    range_max: float = 3.5,
) -> SimpleNamespace:
    """构造轻量 LaserScan 桩消息。"""
    return SimpleNamespace(
        ranges=ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        range_max=range_max,
    )


class TestGridCoordinates:
    """世界坐标与栅格索引互转测试。"""

    def test_round_trip_center(self, planner: SimpleNamespace) -> None:
        cell = planner.w2c(0.0, 0.0)
        assert cell == (80, 80)
        wx, wy = planner.c2w(*cell)
        assert math.isclose(wx, 0.025, abs_tol=1e-9)
        assert math.isclose(wy, 0.025, abs_tol=1e-9)

    def test_in_bounds_edges(self, planner: SimpleNamespace) -> None:
        assert planner.w2c(-4.0, -4.0) == (0, 0)
        assert planner.w2c(3.99, 3.99) == (159, 159)

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            (-4.02, 0.0),   # 回归：旧版 int(-0.4) 会误判为索引 0
            (0.0, -4.01),
            (4.0, 0.0),     # 上界开区间排除
            (0.0, 4.0),
            (-10.0, 10.0),
        ],
    )
    def test_out_of_bounds_returns_none(
        self, planner: SimpleNamespace, x: float, y: float
    ) -> None:
        assert planner.w2c(x, y) is None


class TestIntegrateScanAndCostmap:
    """占据栅格 Log-Odds 更新与膨胀代价场测试。"""

    def test_integrate_scan_updates_free_and_occupied(
        self, planner: SimpleNamespace
    ) -> None:
        # 单条射线朝 +X 方向命中 1.0 m 处
        planner.STATE["scan"] = _make_scan([1.0], angle_min=0.0, angle_increment=0.1)
        planner.integrate_scan(0.0, 0.0, 0.0)

        ci, cj = planner.w2c(0.0, 0.0)
        mid_i, mid_j = planner.w2c(0.5, 0.0)
        hit_i, hit_j = planner.w2c(1.0, 0.0)

        assert planner.logodds[cj, ci] < 0.0
        assert planner.logodds[mid_j, mid_i] < 0.0
        assert planner.logodds[hit_j, hit_i] > 0.0

    def test_integrate_scan_filters_invalid_ranges_and_clamps(
        self, planner: SimpleNamespace
    ) -> None:
        planner.STATE["scan"] = _make_scan(
            [0.05, 3.49, float("nan"), float("inf"), 1.0],
            angle_min=0.0,
            angle_increment=0.0,
            range_max=3.5,
        )
        for _ in range(10):
            planner.integrate_scan(0.0, 0.0, 0.0)

        assert float(planner.logodds.max()) <= planner.LO_CLAMP + 1e-6
        assert float(planner.logodds.min()) >= -planner.LO_CLAMP - 1e-6
        # 无效测量不得污染原点以外的极远格
        far_i, far_j = planner.w2c(3.4, 0.0)
        assert planner.logodds[far_j, far_i] == 0.0

    def test_integrate_scan_out_of_bounds_pose_no_crash(
        self, planner: SimpleNamespace
    ) -> None:
        planner.STATE["scan"] = _make_scan([1.0], angle_min=0.0, angle_increment=0.1)
        planner.integrate_scan(-4.5, 0.0, 0.0)
        assert float(np.abs(planner.logodds).sum()) == 0.0

    def test_build_costmap_inflation_bands(self, planner: SimpleNamespace) -> None:
        oi, oj = 80, 80
        planner.logodds[oj, oi] = 2.0  # 明确占据
        occ, dist, cost = planner.build_costmap()

        assert bool(occ[oj, oi]) is True
        assert dist[oj, oi] == 0
        assert cost[oj, oi] == 100
        # 致死边界以内（距离 <= R_LETHAL）必须为 100
        assert cost[oj, oi + planner.R_LETHAL] == 100
        # 软代价带内应介于 (0, 100) 且随距离单调递减
        c_near = int(cost[oj, oi + planner.R_LETHAL + 1])
        c_far = int(cost[oj, oi + planner.R_SOFT - 1])
        assert 0 < c_far < c_near < 100
        # 超出软代价半径的远场代价必须为 0
        assert cost[oj, oi + planner.R_SOFT + 1] == 0


class TestAStar:
    """8 邻域 A* 路径规划测试。"""

    def test_astar_none_endpoints(self, planner: SimpleNamespace) -> None:
        _, dist, _ = planner.build_costmap()
        occ = np.zeros_like(dist, dtype=bool)
        assert planner.astar(None, (10, 10), dist, occ) is None
        assert planner.astar((10, 10), None, dist, occ) is None

    def test_astar_open_space_reaches_goal(self, planner: SimpleNamespace) -> None:
        planner.logodds[:, :] = -1.0  # 全部已知自由
        occ, dist, _ = planner.build_costmap()
        start, goal = (20, 20), (40, 30)
        path = planner.astar(start, goal, dist, occ)
        assert path is not None
        assert path[0] == start
        assert path[-1] == goal
        # 每一步必须满足 8 邻域连续性
        for (i0, j0), (i1, j1) in zip(path, path[1:]):
            assert max(abs(i1 - i0), abs(j1 - j0)) == 1

    def test_astar_detours_around_wall_and_respects_lethal_margin(
        self, planner: SimpleNamespace
    ) -> None:
        planner.logodds[:, :] = -1.0
        # 在 x=80 处构造带上方缺口的垂直墙体
        planner.logodds[0:100, 80] = 2.0
        occ, dist, _ = planner.build_costmap()
        start, goal = (60, 50), (100, 50)

        path = planner.astar(start, goal, dist, occ)
        assert path is not None
        assert path[0] == start and path[-1] == goal
        # 路径不得穿越致死膨胀区（起点之后）
        assert all(dist[j, i] > planner.R_LETHAL for (i, j) in path[1:])
        # 必须绕过墙体上方缺口
        assert max(j for _, j in path) > 100

    def test_astar_returns_none_when_enclosed(self, planner: SimpleNamespace) -> None:
        planner.logodds[:, :] = -1.0
        # 围死目标点周围的矩形墙
        planner.logodds[70:91, 70] = 2.0
        planner.logodds[70:91, 90] = 2.0
        planner.logodds[70, 70:91] = 2.0
        planner.logodds[90, 70:91] = 2.0
        occ, dist, _ = planner.build_costmap()

        assert planner.astar((20, 20), (80, 80), dist, occ) is None

    def test_astar_prefers_known_free_over_unknown(
        self, planner: SimpleNamespace
    ) -> None:
        # 上半侧（j=40）设为已知自由，中间直连线（j=30）保留未知
        planner.logodds[:, :] = 0.0
        planner.logodds[35:45, 20:61] = -1.0
        planner.logodds[30:35, 20] = -1.0
        planner.logodds[30:35, 60] = -1.0
        occ, dist, _ = planner.build_costmap()

        path = planner.astar((20, 30), (60, 30), dist, occ)
        assert path is not None
        assert path[0] == (20, 30) and path[-1] == (60, 30)
        # 已知自由区域代价更低，路径应明显偏向 j >= 35 一侧
        assert sum(1 for _, j in path if j >= 35) > 0


class TestPurePursuit:
    """Pure Pursuit 速度与角速度跟踪控制测试。"""

    def test_empty_path_stops(self, planner: SimpleNamespace) -> None:
        assert planner.pure_pursuit([], 0.0, 0.0, 0.0, 1.0) == (0.0, 0.0)

    def test_straight_path_commands_forward_zero_turn(
        self, planner: SimpleNamespace
    ) -> None:
        path = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.5, 0.0)]
        v, w = planner.pure_pursuit(path, 0.0, 0.0, 0.0, 1.5)
        assert math.isclose(v, planner.V_MAX, abs_tol=1e-6)
        assert math.isclose(w, 0.0, abs_tol=1e-6)

    def test_steering_direction_and_angular_clamp(
        self, planner: SimpleNamespace
    ) -> None:
        left_path = [(0.0, 0.0), (0.2, 0.45)]
        right_path = [(0.0, 0.0), (0.2, -0.45)]

        vl, wl = planner.pure_pursuit(left_path, 0.0, 0.0, 0.0, 2.0)
        vr, wr = planner.pure_pursuit(right_path, 0.0, 0.0, 0.0, 2.0)

        assert wl > 0.0 and wr < 0.0
        assert planner.V_MIN <= vl <= planner.V_MAX
        assert planner.V_MIN <= vr <= planner.V_MAX
        assert -planner.W_MAX <= wl <= planner.W_MAX
        assert -planner.W_MAX <= wr <= planner.W_MAX

    def test_near_goal_respects_current_vmin_floor(
        self, planner: SimpleNamespace
    ) -> None:
        path = [(0.0, 0.0), (0.1, 0.0)]
        v, w = planner.pure_pursuit(path, 0.0, 0.0, 0.0, 0.01)
        assert math.isclose(v, planner.V_MIN, abs_tol=1e-6)
        assert math.isclose(w, 0.0, abs_tol=1e-6)

    @pytest.mark.parametrize(
        ("tgt_x", "tgt_y", "expected_sign"),
        [
            (-1.0, 0.0, 1.0),     # 正后方 |α| = π：必须原地转向不得倒退/背离目标直行
            (-0.2, 0.5, 1.0),     # 左后方 α > TURN_IN_PLACE_RAD
            (-0.2, -0.5, -1.0),   # 右后方 α < -TURN_IN_PLACE_RAD
        ],
    )
    def test_large_heading_error_turns_in_place(
        self,
        planner: SimpleNamespace,
        tgt_x: float,
        tgt_y: float,
        expected_sign: float,
    ) -> None:
        path = [(0.0, 0.0), (tgt_x, tgt_y)]
        v, w = planner.pure_pursuit(path, 0.0, 0.0, 0.0, 1.0)
        assert v == 0.0
        assert math.isclose(w, expected_sign * min(planner.W_MAX, 0.90), abs_tol=1e-6)


class TestFallbackAndWatchdog:
    """P0-06 / P0-07：起点/目标落入膨胀区逃脱回退与首帧等待配置回归测试。"""

    def test_find_nearest_safe_cell(self, planner: SimpleNamespace) -> None:
        planner.logodds[80, 80] = 2.0
        _, dist, _ = planner.build_costmap()

        assert planner.find_nearest_safe_cell(None, dist, radius=8) is None
        safe = planner.find_nearest_safe_cell((80, 80), dist, radius=8)
        assert safe is not None
        assert dist[safe[1], safe[0]] > planner.R_LETHAL
        # 若搜索半径小于致死半径，应返回 None
        assert planner.find_nearest_safe_cell((80, 80), dist, radius=1) is None

    def test_plan_with_fallback_escapes_lethal_start(
        self, planner: SimpleNamespace
    ) -> None:
        planner.logodds[:, :] = -1.0
        # 构造障碍使起点 (80, 80) 深陷致死膨胀带内（四周 8 邻域均 <= R_LETHAL）
        planner.logodds[80, 79:82] = 2.0
        occ, dist, _ = planner.build_costmap()
        start, goal = (80, 80), (105, 80)
        assert dist[start[1], start[0]] <= planner.R_LETHAL
        # 原生 astar 对被致死带完全包围的起点可能无法规划，plan_with_fallback 必须逃脱
        path = planner.plan_with_fallback(start, goal, dist, occ, radius=8)
        assert path is not None
        assert path[0] == start
        assert path[-1] == goal
        assert dist[path[1][1], path[1][0]] > planner.R_LETHAL

    def test_plan_with_fallback_snaps_goal_out_of_inflation(
        self, planner: SimpleNamespace
    ) -> None:
        planner.logodds[:, :] = -1.0
        planner.logodds[80, 80] = 2.0
        occ, dist, _ = planner.build_costmap()
        start, goal = (50, 80), (80, 80)
        assert dist[goal[1], goal[0]] <= planner.R_LETHAL

        path = planner.plan_with_fallback(start, goal, dist, occ, radius=8)
        assert path is not None
        assert path[0] == start
        assert dist[path[-1][1], path[-1][0]] > planner.R_LETHAL

    def test_plan_with_fallback_returns_none_when_enclosed(
        self, planner: SimpleNamespace
    ) -> None:
        planner.logodds[:, :] = -1.0
        planner.logodds[65:96, 65] = 2.0
        planner.logodds[65:96, 95] = 2.0
        planner.logodds[65, 65:96] = 2.0
        planner.logodds[95, 65:96] = 2.0
        occ, dist, _ = planner.build_costmap()
        assert planner.plan_with_fallback((20, 20), (80, 80), dist, occ) is None

    def test_wait_first_odom_timeout_configured(
        self, planner: SimpleNamespace
    ) -> None:
        assert planner.WAIT_FIRST_ODOM_S >= 60.0
