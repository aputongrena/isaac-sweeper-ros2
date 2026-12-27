"""代价地图指数衰减膨胀层（Inflation Layer）与路径平滑器（Path Smoother）离线单元测试。"""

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

from dwa_local_planner import Costmap2D, InflationConfig  # noqa: E402
from path_smoother import (  # noqa: E402
    PathSmoother,
    PathSmootherConfig,
    build_inflated_costmap,
    compute_path_metrics,
    smooth_path,
)


class TestZeroHeavyDependencies:
    """确认新增与修改的纯 Python 算法模块零外部重依赖。"""

    def test_path_smoother_only_stdlib_and_local_module(self) -> None:
        source = (SRC_DIR / "path_smoother.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported <= {"__future__", "dataclasses", "math", "time", "typing", "dwa_local_planner"}

    def test_dwa_module_remains_pure_stdlib(self) -> None:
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


class TestInflationLayer:
    """Costmap2D 指数衰减膨胀层（对齐 Nav2 语义）测试。"""

    def test_nav2_exponential_decay_exact_and_monotonic(self) -> None:
        grid = [[0.0 for _ in range(41)] for _ in range(41)]
        grid[20][20] = 100.0
        base = Costmap2D(grid, origin_x=-1.0, origin_y=-1.0, resolution=0.05, lethal_cost=100.0)
        cfg = InflationConfig(robot_radius=0.15, inflation_radius=0.50, cost_scaling_factor=5.0)
        inf_cm = base.apply_inflation(cfg)

        # 不应原地污染原图
        assert base.data[20][21] == 0.0

        cx, cy = inf_cm.cell_to_world(20, 20)
        # 致死中心 d=0
        assert inf_cm.get_cost(cx, cy) == 100.0
        assert inf_cm.is_lethal(cx, cy) is True
        assert inf_cm.is_inscribed(cx, cy) is True
        assert inf_cm.distance_to_lethal(cx, cy) == 0.0

        # 内切圆内 0 < d <= 0.15（距中心 2 格 = 0.10 m）
        ix, iy = inf_cm.cell_to_world(22, 20)
        assert inf_cm.get_cost(ix, iy) == 99.0
        assert inf_cm.is_lethal(ix, iy) is False
        assert inf_cm.is_inscribed(ix, iy) is True
        assert math.isclose(inf_cm.distance_to_lethal(ix, iy), 0.10, abs_tol=1e-9)

        # 指数衰减区：d = 0.20, 0.30, 0.45 m
        prev_c = inf_cm.get_cost(ix, iy)
        for cells in (4, 6, 9):
            dist_m = cells * 0.05
            wx, wy = inf_cm.cell_to_world(20 + cells, 20)
            c = inf_cm.get_cost(wx, wy)
            expected = 99.0 * math.exp(-5.0 * (dist_m - 0.15))
            assert math.isclose(c, expected, rel_tol=1e-5, abs_tol=1e-4)
            assert c < prev_c
            assert inf_cm.is_inscribed(wx, wy) is False
            prev_c = c

        # 超出膨胀半径 d = 0.55 m（11 格）保持自由 0
        fx, fy = inf_cm.cell_to_world(31, 20)
        assert inf_cm.get_cost(fx, fy) == 0.0
        assert math.isinf(inf_cm.distance_to_lethal(fx, fy))

        info = inf_cm.get_inflation_info()
        assert info["inflated"] is True
        assert info["inflation_radius"] == 0.50
        assert info["cost_scaling_factor"] == 5.0

    def test_scaling_factor_controls_decay_rate(self) -> None:
        grid = [[0.0 for _ in range(31)] for _ in range(31)]
        grid[15][15] = 100.0
        base = Costmap2D(grid, origin_x=-0.75, origin_y=-0.75, resolution=0.05)
        gentle = base.apply_inflation(robot_radius=0.10, inflation_radius=0.50, cost_scaling_factor=2.0)
        steep = base.apply_inflation(robot_radius=0.10, inflation_radius=0.50, cost_scaling_factor=8.0)
        wx, wy = base.cell_to_world(21, 15)  # d = 0.30 m
        assert steep.get_cost(wx, wy) < gentle.get_cost(wx, wy)

    def test_unknown_cells_and_numpy_and_jagged_input(self) -> None:
        arr = np.zeros((21, 21), dtype=np.int16)
        arr[10, 10] = 100
        arr[10, 13] = -1  # 未知格
        base = Costmap2D(arr, origin_x=0.0, origin_y=0.0, resolution=0.05)
        keep_unk = base.apply_inflation(InflationConfig(robot_radius=0.05, inflation_radius=0.35, inflate_unknown=False))
        fill_unk = base.apply_inflation(InflationConfig(robot_radius=0.05, inflation_radius=0.35, inflate_unknown=True))
        assert keep_unk.data[10][13] == -1.0
        assert keep_unk.get_cost(*keep_unk.cell_to_world(13, 10)) == keep_unk.unknown_cost
        assert fill_unk.data[10][13] > 0.0

        # 空图与锯齿行/NaN 格均安全处理
        empty = Costmap2D([]).apply_inflation()
        assert empty.height == 0 and empty.width == 0
        jagged = Costmap2D([[0, float("nan")], [100]], origin_x=0.0, origin_y=0.0, resolution=0.1)
        j_inf = jagged.apply_inflation(robot_radius=0.05, inflation_radius=0.25, cost_scaling_factor=5.0)
        assert j_inf.is_lethal(0.15, 0.05) is True  # NaN 格视为致死
        # (0,0) 距最近致死格 0.10 m > robot_radius(0.05)，精确值 = 99 * exp(-5 * 0.05)
        assert math.isclose(j_inf.data[0][0], 99.0 * math.exp(-0.25), rel_tol=1e-5, abs_tol=1e-4)

    def test_from_obstacles_and_solid_block_matches_exact_distance(self) -> None:
        obstacles = [
            (0.0, 0.0),                        # 点
            (1.0, 0.0, 0.20),                  # 圆
            (-1.2, -0.6, -0.3, 0.3),           # 实心 AABB 块（验证内部跳过优化无误差）
        ]
        cm = build_inflated_costmap(
            obstacles,
            width=80,
            height=80,
            origin_x=-2.0,
            origin_y=-2.0,
            resolution=0.05,
            inflation=InflationConfig(robot_radius=0.15, inflation_radius=0.45, cost_scaling_factor=4.0),
        )
        assert cm.is_lethal(0.0, 0.0) is True
        assert cm.is_lethal(1.0, 0.0) is True
        assert cm.is_lethal(-0.9, 0.0) is True
        # AABB 块右侧边缘 x=-0.6，距其 0.15 m 处 x=-0.45 应处于内切膨胀区或致死外缘附近
        assert cm.get_cost(-0.48, 0.0) > 80.0
        # 远离障碍的左上角应保持自由
        assert cm.get_cost(1.6, 1.6) == 0.0

        # 验证从已有 Costmap2D 再次 build_inflated_costmap 也可正常调用
        cm2 = build_inflated_costmap(cm, inflation=InflationConfig(robot_radius=0.15, inflation_radius=0.50))
        assert cm2.inflation_config is not None and cm2.inflation_config.inflation_radius == 0.50

    @pytest.mark.parametrize(
        "bad_cfg",
        [
            {"robot_radius": -0.1},
            {"robot_radius": 0.6, "inflation_radius": 0.5},
            {"inflation_radius": -0.2},
            {"cost_scaling_factor": 0.0},
            {"cost_scaling_factor": -2.0},
            {"cost_scaling_factor": float("nan")},
            {"robot_radius": float("inf")},
            {"inscribed_cost": 0.0},
            {"inscribed_cost": 100.0},
            {"inscribed_cost": 120.0},
            {"inscribed_cost": True},
        ],
    )
    def test_invalid_inflation_config_rejected(self, bad_cfg) -> None:
        base = Costmap2D([[0.0]], resolution=0.05, lethal_cost=100.0)
        with pytest.raises(ValueError):
            base.apply_inflation(InflationConfig(**bad_cfg))


class TestPathSmootherModesAndMetrics:
    """路径平滑模式与几何指标测试。"""

    @pytest.mark.parametrize("mode", ("gradient", "cubic_spline", "hybrid"))
    def test_smooths_sharp_l_turn_and_reduces_curvature(self, mode: str) -> None:
        # 90° 尖角折线（0.25 m 均匀路点，对齐 benchmark_planners 折线密度）
        raw = [(0.25 * k, 0.0) for k in range(7)] + [(1.5, 0.25 * k) for k in range(1, 7)]
        res = smooth_path(raw, config=PathSmootherConfig(mode=mode))
        assert res.status == "SMOOTHED"
        assert res.fallback_used is False
        assert res.path[0] == raw[0]
        assert res.path[-1] == raw[-1]
        assert all(math.isfinite(px) and math.isfinite(py) for px, py in res.path)
        assert res.after_metrics.max_turn_angle_rad < res.before_metrics.max_turn_angle_rad
        if mode in ("gradient", "hybrid"):
            assert res.after_metrics.max_curvature < res.before_metrics.max_curvature
        else:
            # 纯插值三次样条必经原始 90° 顶点，局部会出现轻微过冲，但拐角连续化后转折角明显下降
            assert res.after_metrics.max_turn_angle_rad < res.before_metrics.max_turn_angle_rad * 0.70

    def test_straight_line_stays_straight(self) -> None:
        raw = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0)]
        res = smooth_path(raw)
        assert res.status == "SMOOTHED"
        assert math.isclose(res.after_metrics.length_m, 2.0, abs_tol=1e-6)
        assert math.isclose(res.after_metrics.max_curvature, 0.0, abs_tol=1e-6)
        assert all(abs(py) < 1e-6 for _, py in res.path)

    def test_repulsion_keeps_path_outside_inflation_inscribed_zone(self) -> None:
        # 障碍置于拐角内侧，原始折线保持安全净距 (0.48 - 0.20 - 0.17 = 0.11 m > 0.04 m)，
        # 若只做平滑会把路径拽进柱子内切膨胀区，膨胀排斥 + 防碰撞校验须始终保持安全
        pillar = [(1.05, 0.48, 0.20)]
        cm = build_inflated_costmap(
            pillar,
            width=120,
            height=120,
            origin_x=-1.0,
            origin_y=-1.0,
            resolution=0.05,
            inflation=InflationConfig(robot_radius=0.17, inflation_radius=0.55, cost_scaling_factor=5.0),
        )
        raw = [(0.0, 0.0), (0.8, 0.0), (1.6, 0.0), (1.6, 0.8), (1.6, 1.6)]
        cfg = PathSmootherConfig(mode="hybrid", weight_smooth=0.75, weight_data=0.10, weight_obstacle=0.35)
        orig_m = compute_path_metrics(raw, costmap=cm, obstacles=pillar, robot_radius=0.17)
        assert orig_m.max_cost < cfg.max_allowed_cost and orig_m.min_clearance_m > cfg.safety_margin
        res = smooth_path(raw, costmap=cm, obstacles=pillar, config=cfg)
        assert res.after_metrics.max_cost < cfg.max_allowed_cost
        assert res.after_metrics.min_clearance_m > cfg.safety_margin
        assert res.path[0] == raw[0] and res.path[-1] == raw[-1]

    def test_compute_path_metrics_handles_costmap_as_obstacles(self) -> None:
        cm = build_inflated_costmap([(1.0, 0.0, 0.20)], width=80, height=80, origin_x=-1.0, origin_y=-1.0, resolution=0.05)
        m_safe = compute_path_metrics([(0.0, 0.8), (1.0, 0.8), (2.0, 0.8)], obstacles=cm)
        assert math.isclose(m_safe.length_m, 2.0, abs_tol=1e-6)
        assert math.isclose(m_safe.max_curvature, 0.0, abs_tol=1e-6)
        assert m_safe.max_cost < 10.0

        m_empty = compute_path_metrics([])
        assert m_empty.num_points == 0 and m_empty.length_m == 0.0
        m_one = compute_path_metrics([(0.2, 0.3)], obstacles=cm)
        assert m_one.num_points == 1 and m_one.length_m == 0.0


class TestCollisionSafetyAndFallback:
    """死胡同与贴墙急弯防穿墙回退校验测试。"""

    def test_wall_crossing_original_path_falls_back_original(self) -> None:
        wall = [(0.9, 1.1, -1.0, 1.0)]
        cm = build_inflated_costmap(wall, width=100, height=100, origin_x=-2.0, origin_y=-2.0, resolution=0.05)
        # 原始路径直接穿墙（典型死胡同/非法全局路径输入）
        bad_path = [(0.0, 0.0), (0.5, 0.0), (1.5, 0.0), (2.0, 0.0)]
        res = smooth_path(bad_path, costmap=cm, obstacles=wall)
        assert res.fallback_used is True
        assert res.status == "FALLBACK_ORIGINAL"
        assert res.path == bad_path

    def test_tight_pillar_corner_never_cuts_through_obstacle(self) -> None:
        # 极紧 L 型折角贴着柱子外缘绕行（原始净距 0.45 - (-0.05) - 0.20 - 0.17 = 0.13 m > 0.04 m），
        # 强平滑权重下若发生切角必然撞柱，验证安全校验/回退绝不放行危险路径
        pillar = [(1.12, 0.45, 0.20)]
        cm = build_inflated_costmap(
            pillar,
            width=120,
            height=120,
            origin_x=-1.0,
            origin_y=-1.0,
            resolution=0.05,
            inflation=InflationConfig(robot_radius=0.17, inflation_radius=0.50, cost_scaling_factor=5.0),
        )
        raw = [(0.0, -0.05), (0.8, -0.05), (1.65, -0.05), (1.65, 0.8), (1.65, 1.6)]
        # 先确认原始折线确实安全
        orig_m = compute_path_metrics(raw, costmap=cm, obstacles=pillar, robot_radius=0.17)
        assert orig_m.max_cost < 98.5 and orig_m.min_clearance_m > 0.04

        aggressive = PathSmootherConfig(
            mode="cubic_spline",
            weight_smooth=0.9,
            weight_data=0.05,
            weight_obstacle=0.0,
            robot_radius=0.17,
            safety_margin=0.04,
            max_allowed_cost=98.5,
        )
        res = smooth_path(raw, costmap=cm, obstacles=pillar, config=aggressive)
        # 不论是否触发部分/完全回退，最终路径必须 100% 不进障碍或内切膨胀区
        assert res.after_metrics.max_cost < 98.5
        assert res.after_metrics.min_clearance_m > 0.04

    def test_dead_end_u_corridor_fallback_never_penetrates_walls(self) -> None:
        # 极窄 U 型死胡同：入口贴墙折返，任何切角都会擦碰墙壁
        walls = [
            (-0.5, 1.5, 0.55, 0.70),    # 上墙
            (-0.5, 1.5, -0.70, -0.55),  # 下墙
            (1.35, 1.50, -0.70, 0.70),  # 死胡同底墙
            (-0.5, 0.85, -0.05, 0.05),  # 中间隔墙，强迫 U 形折返
        ]
        raw = [(0.0, 0.30), (0.7, 0.30), (1.10, 0.30), (1.10, -0.30), (0.7, -0.30), (0.0, -0.30)]
        cfg = PathSmootherConfig(
            mode="cubic_spline",
            robot_radius=0.17,
            safety_margin=0.03,
            max_allowed_cost=98.5,
        )
        res = smooth_path(raw, obstacles=walls, config=cfg)
        # 无论是否回退，绝不能穿透中间隔墙或外墙
        assert res.after_metrics.min_clearance_m > cfg.safety_margin
        assert res.path[0] == raw[0] and res.path[-1] == raw[-1]


class TestPathSmootherRobustnessAndBoundaries:
    """极端输入（NaN/Inf/空路径/单点/两点/畸形类型/非法配置）测试。"""

    @pytest.mark.parametrize(
        "bad_path",
        [
            None,
            [],
            "0,0;1,1",
            b"bytes",
            42,
            [(float("nan"), 0.0), (float("inf"), 1.0), (float("-inf"), -1.0)],
            ["bad", (1.0,), (1 + 2j, 0.0), (None, 0.0)],
        ],
    )
    def test_empty_and_malformed_paths_safe(self, bad_path) -> None:
        res = smooth_path(bad_path)
        assert res.path == []
        assert res.status == "EMPTY_PATH"
        assert res.fallback_used is False

    def test_short_duplicate_and_partial_nan_paths(self) -> None:
        res1 = smooth_path([(1.0, 2.0)])
        assert res1.status == "UNCHANGED_SHORT" and res1.path == [(1.0, 2.0)]

        res2 = smooth_path([(0.0, 0.0), (1.0, 0.0)])
        assert res2.status == "UNCHANGED_SHORT" and res2.path == [(0.0, 0.0), (1.0, 0.0)]

        # 含重复点和 NaN 点的生成器输入
        gen = (pt for pt in [(0.0, 0.0), (0.0, 0.0), (float("nan"), 0.0), (1.0, 0.0), (1.0, 1.0)])
        res3 = smooth_path(gen)
        assert res3.status == "SMOOTHED"
        assert res3.path[0] == (0.0, 0.0) and res3.path[-1] == (1.0, 1.0)

    @pytest.mark.parametrize(
        "bad_cfg",
        [
            {"mode": "unknown"},
            {"resample_spacing": 0.0},
            {"output_spacing": -0.1},
            {"collision_check_step": 0.0},
            {"weight_data": -0.1},
            {"weight_smooth": -0.1},
            {"weight_obstacle": -0.1},
            {"weight_curvature": -0.1},
            {"max_curvature": 0.0},
            {"step_size": 0.0},
            {"tolerance": 0.0},
            {"robot_radius": -0.05},
            {"safety_margin": -0.05},
            {"repulsion_band": -0.1},
            {"max_allowed_cost": 0.0},
            {"cost_repulsion_threshold": -1.0},
            {"max_iters": -1},
            {"max_iters": True},
            {"fallback_attempts": -1},
            {"fallback_attempts": False},
            {"step_size": float("nan")},
        ],
    )
    def test_invalid_smoother_config_rejected(self, bad_cfg) -> None:
        with pytest.raises(ValueError):
            PathSmoother(PathSmootherConfig(**bad_cfg))
