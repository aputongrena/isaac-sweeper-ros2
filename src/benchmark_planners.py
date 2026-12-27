"""Pure Pursuit 与 DWA 局部规划器离线对比基准脚本。

在统一的差速轮动力学约束、相同测试地图与确定性动态障碍物场景下，
直接提取 src/nav_planner_node.py 中的真实 pure_pursuit 函数，并与
src/dwa_local_planner.py 中的 DWALocalPlanner 进行公平对比。

用法：
    python src/benchmark_planners.py
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import math
import pathlib
import sys
import time
from typing import Any, Callable

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dwa_local_planner import (  # noqa: E402
    Costmap2D,
    DWAConfig,
    DWALocalPlanner,
    InflationConfig,
)
from path_smoother import (  # noqa: E402
    PathSmoother,
    PathSmootherConfig,
    compute_path_metrics,
)

# 与 ros_nav_sim.py / nav_planner_node.py 保持一致的基准参数
ROOM_HALF = 4.0
ROBOT_RADIUS = 0.17
DT = 0.10
MAX_STEPS = 220
GOAL_TOL = 0.28
MAX_ACCEL_V = 1.00
MAX_DECEL_V = 1.50
MAX_ACCEL_W = 2.20
V_MAX = 0.70
W_MAX = 1.10

# 默认膨胀层与路径平滑器参数（对齐 Nav2 概念与车体半径）
DEFAULT_INFLATION_CFG = InflationConfig(
    robot_radius=ROBOT_RADIUS,
    inflation_radius=0.55,
    cost_scaling_factor=5.0,
)
DEFAULT_SMOOTHER_CFG = PathSmootherConfig(
    mode="hybrid",
    resample_spacing=0.22,
    output_spacing=0.16,
    robot_radius=ROBOT_RADIUS,
    safety_margin=0.04,
)

# 与 ros_nav_sim.py 房间家具布局一致的静态 AABB 障碍 (xmin, xmax, ymin, ymax)
ROOM_FURNITURE_BOXES: list[tuple[float, float, float, float]] = [
    (-1.15, 1.15, 2.85, 3.75),    # 沙发底座
    (-1.15, 1.15, 3.60, 3.76),    # 沙发靠背
    (-0.80, 0.80, 0.875, 1.725),  # 茶几
    (-2.61, -1.99, 0.99, 1.61),   # 左侧椅子
    (1.99, 2.61, 0.99, 1.61),     # 右侧椅子
    (2.84, 3.36, -2.86, -2.34),   # 花盆
    (-3.675, -3.125, -1.05, 1.05),  # 电视柜
    (1.50, 2.90, 3.15, 3.55),     # 书架
]

# 四周房间内壁 AABB 障碍
ROOM_WALL_BOXES: list[tuple[float, float, float, float]] = [
    (-4.12, 4.12, 4.00, 4.12),    # 北墙
    (-4.12, 4.12, -4.12, -4.00),  # 南墙
    (4.00, 4.12, -4.00, 4.00),    # 东墙
    (-4.12, -4.00, -4.00, 4.00),  # 西墙
]


def _wrap_angle(angle: float) -> float:
    """将弧度角归一化到 [-pi, pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(value: float, low: float, high: float) -> float:
    """将数值钳位到 [low, high]。"""
    return max(low, min(high, value))


def _load_repo_pure_pursuit() -> Callable[..., tuple[float, float]]:
    """通过 AST 从 src/nav_planner_node.py 提取真实 pure_pursuit 及其常量。"""
    nav_path = SRC_DIR / "nav_planner_node.py"
    source = nav_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(nav_path))
    wanted = {
        "V_MAX",
        "W_MAX",
        "V_MIN",
        "LOOKAHEAD",
        "GOAL_TOL",
        "TURN_IN_PLACE_RAD",
        "pure_pursuit",
    }
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {
                t.id for t in node.targets if isinstance(t, ast.Name)
            } | {
                elt.id
                for t in node.targets
                if isinstance(t, ast.Tuple)
                for elt in t.elts
                if isinstance(elt, ast.Name)
            }
            if targets & wanted:
                selected.append(node)

    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {"math": math}
    exec(compile(mod, str(nav_path), "exec"), ns)
    return ns["pure_pursuit"]


class PurePursuitAdapter:
    """将仓库原有 pure_pursuit 封装为统一的 compute_cmd(pose, vel, path, obstacles) 接口。"""

    def __init__(self, pure_pursuit_fn: Callable[..., tuple[float, float]] | None = None) -> None:
        self._fn = pure_pursuit_fn if pure_pursuit_fn is not None else _load_repo_pure_pursuit()

    def compute_cmd(
        self,
        pose: tuple[float, float, float],
        vel: tuple[float, float],
        path: list[tuple[float, float]],
        obstacles: list[Any] | None = None,
    ) -> tuple[float, float]:
        """调用原有 Pure Pursuit（几何跟踪控制器，忽略动态局部障碍列表）。"""
        _ = (vel, obstacles)
        if not path:
            return (0.0, 0.0)
        x, y, yaw = pose
        gx, gy = path[-1]
        dist_goal = math.hypot(gx - x, gy - y)
        if dist_goal <= GOAL_TOL:
            return (0.0, 0.0)
        return self._fn(path, x, y, yaw, dist_goal)


@dataclass(frozen=True)
class BenchmarkScenario:
    """单条确定性基准测试场景定义。"""

    name: str
    description: str
    start: tuple[float, float, float]
    path: list[tuple[float, float]]
    obstacles_at: Callable[[float], list[Any]]
    static_obstacles: tuple[Any, ...] = ()
    costmap_id: str = "walls_only"
    max_steps: int = MAX_STEPS


@dataclass(frozen=True)
class ScenarioResult:
    """单个规划器在单个场景上的运行指标。"""

    planner: str
    scenario: str
    reached: bool
    collided: bool
    min_clearance_m: float
    avg_time_ms: float
    smoothness_rad_s2: float
    sim_time_s: float
    steps: int
    path_length_m: float = 0.0
    path_max_curvature: float = 0.0
    traj_length_m: float = 0.0
    smooth_time_ms: float = 0.0
    smooth_status: str = "RAW"
    fallback_used: bool = False


def _point_to_aabb_dist(
    px: float, py: float, box: tuple[float, float, float, float]
) -> float:
    x0, x1, y0, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _compute_min_clearance(px: float, py: float, obstacles: list[Any]) -> float:
    """计算机器人表面到当前帧所有障碍物的最小有符号净距（<0 表示发生碰撞）。"""
    best = math.inf
    for obs in obstacles:
        if len(obs) == 2:
            d = math.hypot(px - obs[0], py - obs[1]) - ROBOT_RADIUS
        elif len(obs) == 3:
            d = math.hypot(px - obs[0], py - obs[1]) - obs[2] - ROBOT_RADIUS
        elif len(obs) == 4:
            d = _point_to_aabb_dist(px, py, obs) - ROBOT_RADIUS
        else:
            continue
        if d < best:
            best = d
    return best


def _build_line_path(
    start: tuple[float, float],
    end: tuple[float, float],
    spacing: float = 0.25,
) -> list[tuple[float, float]]:
    """按固定间距插值生成折线参考路径点。"""
    dist = math.hypot(end[0] - start[0], end[1] - start[1])
    n = max(1, int(math.ceil(dist / spacing)))
    return [
        (
            start[0] + (end[0] - start[0]) * k / n,
            start[1] + (end[1] - start[1]) * k / n,
        )
        for k in range(n + 1)
    ]


def build_default_scenarios() -> list[BenchmarkScenario]:
    """构建覆盖静态家具、突发障碍、动态横穿/迎面及窄道蛇形的 6 个基准场景。"""
    room_static = ROOM_WALL_BOXES + ROOM_FURNITURE_BOXES
    furniture_path = (
        _build_line_path((-1.55, -1.20), (-1.45, 0.20))
        + _build_line_path((-1.45, 0.20), (1.35, 0.20))[1:]
        + _build_line_path((1.35, 0.20), (1.50, 1.35))[1:]
    )

    l_turn_path = (
        _build_line_path((-0.40, 0.00), (1.50, 0.00))
        + _build_line_path((1.50, 0.00), (1.50, 2.00))[1:]
    )

    def _dynamic_crossing(t: float) -> list[Any]:
        # 在 x=1.7 处横向匀速往返穿越主通道，周期约 6.0 s
        phase = t % 6.0
        if phase <= 3.0:
            y = -0.95 + 0.63 * phase
        else:
            y = 0.94 - 0.63 * (phase - 3.0)
        return ROOM_WALL_BOXES + [(1.70, y, 0.22)]

    def _dynamic_headon(t: float) -> list[Any]:
        # 迎面逼近并带轻微侧偏的动态障碍物，到达 x=0.6 后停稳
        x_obs = max(0.60, 2.95 - 0.42 * t)
        return ROOM_WALL_BOXES + [(x_obs, 0.06, 0.22)]

    def _sharp_turn_dynamic(t: float) -> list[Any]:
        # 拐角处叠加侧向缓慢移动的干扰障碍
        y_obs = 0.15 + 0.35 * math.sin(0.9 * t)
        return ROOM_WALL_BOXES + [(1.55, y_obs, 0.20)]

    return [
        BenchmarkScenario(
            name="static_furniture",
            description="静态家具房间走廊绕行（对齐 ros_nav_sim 布局）",
            start=(-1.55, -1.20, math.pi / 2),
            path=furniture_path,
            obstacles_at=lambda _t: list(room_static),
            static_obstacles=tuple(room_static),
            costmap_id="room_furniture",
        ),
        BenchmarkScenario(
            name="static_blocker",
            description="直线路径中央突发未知静态圆障",
            start=(0.0, 0.0, 0.0),
            path=_build_line_path((0.0, 0.0), (3.20, 0.0)),
            obstacles_at=lambda _t: ROOM_WALL_BOXES + [(1.60, 0.0, 0.25)],
            static_obstacles=tuple(ROOM_WALL_BOXES),
            costmap_id="walls_only",
        ),
        BenchmarkScenario(
            name="dynamic_crossing",
            description="动态障碍横向往返穿越主通道",
            start=(0.0, 0.0, 0.0),
            path=_build_line_path((0.0, 0.0), (3.30, 0.0)),
            obstacles_at=_dynamic_crossing,
            static_obstacles=tuple(ROOM_WALL_BOXES),
            costmap_id="walls_only",
        ),
        BenchmarkScenario(
            name="dynamic_headon",
            description="动态障碍沿主航线迎面逼近",
            start=(0.0, 0.0, 0.0),
            path=_build_line_path((0.0, 0.0), (3.20, 0.0)),
            obstacles_at=_dynamic_headon,
            static_obstacles=tuple(ROOM_WALL_BOXES),
            costmap_id="walls_only",
        ),
        BenchmarkScenario(
            name="narrow_slalom",
            description="交错双障碍蛇形窄道避让",
            start=(0.0, 0.0, 0.0),
            path=_build_line_path((0.0, 0.0), (3.40, 0.0)),
            obstacles_at=lambda _t: ROOM_WALL_BOXES + [
                (1.10, 0.26, 0.22),
                (2.20, -0.26, 0.22),
            ],
            static_obstacles=tuple(ROOM_WALL_BOXES),
            costmap_id="walls_only",
        ),
        BenchmarkScenario(
            name="turn_with_dynamic",
            description="90° 急转弯叠加拐角动态干扰障碍",
            start=(-0.40, 0.0, 0.0),
            path=l_turn_path,
            obstacles_at=_sharp_turn_dynamic,
            static_obstacles=tuple(ROOM_WALL_BOXES),
            costmap_id="walls_only",
        ),
    ]


def _step_diff_drive(
    pose: tuple[float, float, float],
    vel: tuple[float, float],
    cmd: tuple[float, float],
    dt: float = DT,
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """按统一的加减速度与最大速度约束推进差速轮仿真一步。"""
    cur_v, cur_w = vel
    cmd_v = _clamp(float(cmd[0]), 0.0, V_MAX)
    cmd_w = _clamp(float(cmd[1]), -W_MAX, W_MAX)

    next_v = _clamp(cmd_v, cur_v - MAX_DECEL_V * dt, cur_v + MAX_ACCEL_V * dt)
    next_w = _clamp(cmd_w, cur_w - MAX_ACCEL_W * dt, cur_w + MAX_ACCEL_W * dt)

    x, y, yaw = pose
    if abs(next_w) < 1e-6:
        nx = x + next_v * math.cos(yaw) * dt
        ny = y + next_v * math.sin(yaw) * dt
        nyaw = yaw
    else:
        r = next_v / next_w
        nyaw = yaw + next_w * dt
        nx = x + r * (math.sin(nyaw) - math.sin(yaw))
        ny = y + r * (math.cos(yaw) - math.cos(nyaw))
        nyaw = _wrap_angle(nyaw)
    return (nx, ny, nyaw), (next_v, next_w)


def _build_static_costmap_cache(
    scenarios: list[BenchmarkScenario],
) -> dict[str, Costmap2D]:
    """按场景静态先验地图构建带指数衰减膨胀层的 Costmap2D 缓存（不偷看未来动态障碍）。"""
    cache: dict[str, Costmap2D] = {}
    for sc in scenarios:
        if sc.costmap_id not in cache:
            static_obs = list(sc.static_obstacles) if sc.static_obstacles else list(ROOM_WALL_BOXES)
            cache[sc.costmap_id] = Costmap2D.from_obstacles(
                static_obs,
                width=160,
                height=160,
                origin_x=-ROOM_HALF,
                origin_y=-ROOM_HALF,
                resolution=0.05,
                lethal_cost=100.0,
                inflation=DEFAULT_INFLATION_CFG,
            )
    return cache


def _downsample_costmap_for_viewer(cm: Costmap2D, factor: int = 4) -> dict[str, Any]:
    """将 160x160 膨胀代价图按块取最大值降采样为紧凑整数矩阵，供离线 HTML 叠加渲染。"""
    out_h = max(1, cm.height // factor)
    out_w = max(1, cm.width // factor)
    rows: list[list[int]] = []
    for bj in range(out_h):
        j0 = bj * factor
        j1 = min(cm.height, j0 + factor)
        out_row: list[int] = []
        for bi in range(out_w):
            i0 = bi * factor
            i1 = min(cm.width, i0 + factor)
            peak = 0.0
            for j in range(j0, j1):
                src = cm.data[j]
                for i in range(i0, min(i1, len(src))):
                    val = float(src[i])
                    if val > peak:
                        peak = val
            out_row.append(int(round(min(100.0, max(0.0, peak)))))
        rows.append(out_row)
    return {
        "width": out_w,
        "height": out_h,
        "origin_x": cm.origin_x,
        "origin_y": cm.origin_y,
        "resolution": round(cm.resolution * factor, 4),
        "grid": rows,
    }


def run_scenario(
    planner_name: str,
    planner: Any,
    scenario: BenchmarkScenario,
    *,
    active_path: list[tuple[float, float]] | None = None,
    costmap: Costmap2D | None = None,
    smooth_time_ms: float = 0.0,
    smooth_status: str = "RAW",
    fallback_used: bool = False,
    record_trace: bool = False,
) -> ScenarioResult | tuple[ScenarioResult, dict[str, Any]]:
    """运行单个规划器在单个场景中的完整离线闭环仿真并采集指标。

    当 record_trace=True 时，额外返回紧凑的逐帧回放轨迹字典（供交互式 HTML 回放器使用）。
    """
    ref_path = active_path if active_path is not None else scenario.path
    path_metrics = compute_path_metrics(
        ref_path,
        costmap=costmap,
        obstacles=list(scenario.static_obstacles) if scenario.static_obstacles else None,
        robot_radius=ROBOT_RADIUS,
    )

    pose = scenario.start
    vel = (0.0, 0.0)
    gx, gy = ref_path[-1]

    min_clearance = math.inf
    collided = False
    reached = False
    total_cmd_s = 0.0
    w_jerk_sum = 0.0
    traj_length_m = 0.0
    steps = 0
    frames: list[dict[str, Any]] = []

    def _pack_dyn_obs(obs_list: list[Any]) -> list[list[float]]:
        # 跳过固定四面墙，只记录家具或动态圆障以大幅压缩回放体积
        packed: list[list[float]] = []
        for item in obs_list:
            if item in ROOM_WALL_BOXES:
                continue
            packed.append([round(float(v), 3) for v in item])
        return packed

    for step in range(scenario.max_steps):
        sim_t = step * DT
        obs = scenario.obstacles_at(sim_t)
        clr = _compute_min_clearance(pose[0], pose[1], obs)
        if clr < min_clearance:
            min_clearance = clr
        if clr <= 0.0:
            collided = True

        done_now = math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL
        if done_now:
            reached = True
            if record_trace:
                frames.append({
                    "t": round(sim_t, 2),
                    "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                    "v": round(vel[0], 3),
                    "w": round(vel[1], 3),
                    "clr": round(clr, 3),
                    "st": "GOAL_REACHED",
                    "arc": [],
                    "obs": _pack_dyn_obs(obs),
                })
            break

        t0 = time.perf_counter()
        if costmap is not None and isinstance(planner, DWALocalPlanner):
            cmd = planner.compute_cmd(pose, vel, ref_path, obs, costmap=costmap)
        else:
            cmd = planner.compute_cmd(pose, vel, ref_path, obs)
        total_cmd_s += time.perf_counter() - t0

        if record_trace:
            raw_arc = getattr(planner, "last_trajectory", None) or []
            arc = [[round(pt[0], 3), round(pt[1], 3)] for pt in raw_arc[::2]]
            if raw_arc and arc[-1] != [round(raw_arc[-1][0], 3), round(raw_arc[-1][1], 3)]:
                arc.append([round(raw_arc[-1][0], 3), round(raw_arc[-1][1], 3)])
            status = getattr(planner, "last_status", "TRACKING")
            frames.append({
                "t": round(sim_t, 2),
                "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                "v": round(vel[0], 3),
                "w": round(vel[1], 3),
                "clr": round(clr, 3),
                "st": status,
                "arc": arc,
                "obs": _pack_dyn_obs(obs),
            })

        prev_pose = pose
        prev_w = vel[1]
        pose, vel = _step_diff_drive(pose, vel, cmd, DT)
        traj_length_m += math.hypot(pose[0] - prev_pose[0], pose[1] - prev_pose[1])
        w_jerk_sum += abs(vel[1] - prev_w) / DT
        steps += 1

    # 检查末帧到达状态与净距
    final_obs = scenario.obstacles_at(steps * DT)
    final_clr = _compute_min_clearance(pose[0], pose[1], final_obs)
    if final_clr < min_clearance:
        min_clearance = final_clr
    if final_clr <= 0.0:
        collided = True
    if not reached and math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
        reached = True

    if record_trace and (not frames or frames[-1]["t"] < round(steps * DT, 2)):
        frames.append({
            "t": round(steps * DT, 2),
            "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
            "v": round(vel[0], 3),
            "w": round(vel[1], 3),
            "clr": round(final_clr, 3),
            "st": "GOAL_REACHED" if reached else getattr(planner, "last_status", "TIMEOUT"),
            "arc": [],
            "obs": _pack_dyn_obs(final_obs),
        })

    avg_ms = (total_cmd_s / max(1, steps)) * 1000.0
    smoothness = w_jerk_sum / max(1, steps)
    res = ScenarioResult(
        planner=planner_name,
        scenario=scenario.name,
        reached=reached,
        collided=collided,
        min_clearance_m=min_clearance,
        avg_time_ms=avg_ms,
        smoothness_rad_s2=smoothness,
        sim_time_s=round(steps * DT, 2),
        steps=steps,
        path_length_m=path_metrics.length_m,
        path_max_curvature=path_metrics.max_curvature,
        traj_length_m=traj_length_m,
        smooth_time_ms=smooth_time_ms,
        smooth_status=smooth_status,
        fallback_used=fallback_used,
    )
    if not record_trace:
        return res
    trace = {
        "planner": planner_name,
        "reached": reached,
        "collided": collided,
        "min_clearance_m": round(min_clearance, 3),
        "avg_time_ms": round(avg_ms, 3),
        "smoothness_rad_s2": round(smoothness, 3),
        "sim_time_s": res.sim_time_s,
        "steps": steps,
        "path_length_m": round(path_metrics.length_m, 3),
        "path_max_curvature": round(path_metrics.max_curvature, 3),
        "traj_length_m": round(traj_length_m, 3),
        "smooth_time_ms": round(smooth_time_ms, 3),
        "smooth_status": smooth_status,
        "fallback_used": fallback_used,
        "frames": frames,
    }
    return res, trace


def summarize_results(results: list[ScenarioResult]) -> list[dict[str, Any]]:
    """按规划器聚合并计算到达率、无碰撞到达率、路径总长、最大曲率、最小安全裕度与耗时。"""
    grouped: dict[str, list[ScenarioResult]] = {}
    for item in results:
        grouped.setdefault(item.planner, []).append(item)

    summaries: list[dict[str, Any]] = []
    for name, items in grouped.items():
        n = len(items)
        reached_cnt = sum(1 for r in items if r.reached)
        safe_reached_cnt = sum(1 for r in items if r.reached and not r.collided)
        collided_cnt = sum(1 for r in items if r.collided)
        worst_clr = min(r.min_clearance_m for r in items)
        mean_clr = sum(r.min_clearance_m for r in items) / max(1, n)
        avg_ms = sum(r.avg_time_ms for r in items) / max(1, n)
        avg_smooth_ms = sum(r.smooth_time_ms for r in items) / max(1, n)
        smoothness = sum(r.smoothness_rad_s2 for r in items) / max(1, n)
        avg_path_len = sum(r.path_length_m for r in items) / max(1, n)
        avg_traj_len = sum(r.traj_length_m for r in items) / max(1, n)
        max_k_worst = max(r.path_max_curvature for r in items)
        max_k_mean = sum(r.path_max_curvature for r in items) / max(1, n)
        fallback_cnt = sum(1 for r in items if r.fallback_used)
        summaries.append(
            {
                "planner": name,
                "scenarios": n,
                "arrival_rate_pct": (reached_cnt / max(1, n)) * 100.0,
                "safe_arrival_rate_pct": (safe_reached_cnt / max(1, n)) * 100.0,
                "reached": reached_cnt,
                "safe_reached": safe_reached_cnt,
                "collisions": collided_cnt,
                "min_clearance_worst_m": worst_clr,
                "min_clearance_mean_m": mean_clr,
                "avg_path_length_m": avg_path_len,
                "avg_traj_length_m": avg_traj_len,
                "path_max_curvature_worst": max_k_worst,
                "path_max_curvature_mean": max_k_mean,
                "avg_time_ms": avg_ms,
                "avg_smooth_time_ms": avg_smooth_ms,
                "smoothness_rad_s2": smoothness,
                "fallback_count": fallback_cnt,
            }
        )
    return summaries


def run_benchmark() -> tuple[list[ScenarioResult], list[dict[str, Any]]]:
    """执行完整三组对比基准（Pure Pursuit / DWA 原始折线 / Smoothed + DWA）并返回结果。"""
    scenarios = build_default_scenarios()
    costmaps = _build_static_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)
    results: list[ScenarioResult] = []
    for scenario in scenarios:
        static_cm = costmaps[scenario.costmap_id]
        smooth_res = smoother.smooth(
            scenario.path,
            costmap=static_cm,
            obstacles=list(scenario.static_obstacles) if scenario.static_obstacles else None,
        )
        # 每个场景重新实例化规划器，避免内部转向偏好状态跨场景串扰
        results.append(run_scenario("Pure Pursuit", PurePursuitAdapter(), scenario))
        results.append(run_scenario("DWA", DWALocalPlanner(DWAConfig()), scenario))
        results.append(
            run_scenario(
                "Smoothed + DWA",
                DWALocalPlanner(DWAConfig()),
                scenario,
                active_path=smooth_res.path,
                costmap=static_cm,
                smooth_time_ms=smooth_res.elapsed_ms,
                smooth_status=smooth_res.status,
                fallback_used=smooth_res.fallback_used,
            )
        )
    return results, summarize_results(results)


def format_markdown_tables(
    results: list[ScenarioResult],
    summaries: list[dict[str, Any]],
) -> str:
    """将对比结果格式化为清爽易读的 Markdown 表格。"""
    lines: list[str] = []
    lines.append("### 汇总对比表（Pure Pursuit vs 原始折线 + DWA vs 膨胀层平滑路径 + DWA）")
    lines.append("")
    lines.append(
        "| 方案 | 到达率 | 无碰撞到达率 | 均值路径长(m) | 参考最大曲率(均值/最差, 1/m) | 最小安全裕度(最差/均值, m) | 平滑耗时(ms) | 单拍耗时(ms) | 角速度平滑度(rad/s²) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        lines.append(
            f"| {s['planner']} "
            f"| {s['arrival_rate_pct']:.1f}% ({s['reached']}/{s['scenarios']}) "
            f"| {s['safe_arrival_rate_pct']:.1f}% ({s['safe_reached']}/{s['scenarios']}) "
            f"| {s['avg_path_length_m']:.3f} "
            f"| {s['path_max_curvature_mean']:.3f} / {s['path_max_curvature_worst']:.3f} "
            f"| {s['min_clearance_worst_m']:+.3f} / {s['min_clearance_mean_m']:+.3f} "
            f"| {s['avg_smooth_time_ms']:.2f} "
            f"| {s['avg_time_ms']:.3f} "
            f"| {s['smoothness_rad_s2']:.3f} |"
        )

    lines.append("")
    lines.append("### 分场景明细（重点对比：原始折线 + DWA vs 膨胀层平滑路径 + DWA）")
    lines.append("")
    lines.append(
        "| 场景 | 方案 | 路径总长(m) | 最大曲率(1/m) | 最小安全裕度(m) | 到达 | 碰撞 | 平滑耗时(ms) | 单拍耗时(ms) | 状态 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        reached_txt = "是" if r.reached else "否"
        collided_txt = "是" if r.collided else "否"
        lines.append(
            f"| {r.scenario} | {r.planner} "
            f"| {r.path_length_m:.3f} | {r.path_max_curvature:.3f} | {r.min_clearance_m:+.3f} "
            f"| {reached_txt} | {collided_txt} "
            f"| {r.smooth_time_ms:.2f} | {r.avg_time_ms:.3f} | {r.smooth_status} |"
        )
    return "\n".join(lines)


def run_benchmark_with_traces() -> tuple[list[ScenarioResult], list[dict[str, Any]], dict[str, Any]]:
    """执行完整三组对比基准并同时采集逐帧回放轨迹与紧凑膨胀层热力图。"""
    scenarios = build_default_scenarios()
    costmaps = _build_static_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)
    results: list[ScenarioResult] = []
    payload_scenarios: list[dict[str, Any]] = []

    for scenario in scenarios:
        static_cm = costmaps[scenario.costmap_id]
        smooth_res = smoother.smooth(
            scenario.path,
            costmap=static_cm,
            obstacles=list(scenario.static_obstacles) if scenario.static_obstacles else None,
        )
        runs: dict[str, dict[str, Any]] = {}
        entries = [
            ("Pure Pursuit", PurePursuitAdapter(), scenario.path, None, 0.0, "RAW", False),
            ("DWA", DWALocalPlanner(DWAConfig()), scenario.path, None, 0.0, "RAW", False),
            (
                "Smoothed + DWA",
                DWALocalPlanner(DWAConfig()),
                smooth_res.path,
                static_cm,
                smooth_res.elapsed_ms,
                smooth_res.status,
                smooth_res.fallback_used,
            ),
        ]
        for name, planner, ref_path, cm, sm_ms, sm_st, fb in entries:
            res, trace = run_scenario(
                name,
                planner,
                scenario,
                active_path=ref_path,
                costmap=cm,
                smooth_time_ms=sm_ms,
                smooth_status=sm_st,
                fallback_used=fb,
                record_trace=True,
            )
            results.append(res)
            runs[name] = trace
        payload_scenarios.append({
            "name": scenario.name,
            "description": scenario.description,
            "path": [[round(px, 3), round(py, 3)] for px, py in scenario.path],
            "smoothed_path": [[round(px, 3), round(py, 3)] for px, py in smooth_res.path],
            "smooth_meta": {
                "status": smooth_res.status,
                "fallback_used": smooth_res.fallback_used,
                "elapsed_ms": round(smooth_res.elapsed_ms, 3),
                "before_length_m": round(smooth_res.before_metrics.length_m, 3),
                "after_length_m": round(smooth_res.after_metrics.length_m, 3),
                "before_max_k": round(smooth_res.before_metrics.max_curvature, 3),
                "after_max_k": round(smooth_res.after_metrics.max_curvature, 3),
            },
            "costmap_id": scenario.costmap_id,
            "goal": [round(scenario.path[-1][0], 3), round(scenario.path[-1][1], 3)],
            "runs": runs,
        })

    summaries = summarize_results(results)
    payload_costmaps = {
        cid: _downsample_costmap_for_viewer(cm, factor=4)
        for cid, cm in costmaps.items()
    }
    payload = {
        "meta": {
            "room_half": ROOM_HALF,
            "robot_radius": ROBOT_RADIUS,
            "safety_margin": DWAConfig().safety_margin,
            "goal_tol": GOAL_TOL,
            "dt": DT,
            "inflation_radius": DEFAULT_INFLATION_CFG.inflation_radius,
            "cost_scaling_factor": DEFAULT_INFLATION_CFG.cost_scaling_factor,
            "planners": ["Pure Pursuit", "DWA", "Smoothed + DWA"],
        },
        "walls": [[round(v, 3) for v in box] for box in ROOM_WALL_BOXES],
        "costmaps": payload_costmaps,
        "summaries": summaries,
        "scenarios": payload_scenarios,
    }
    return results, summaries, payload


def main() -> None:
    """命令行入口：运行对比基准，打印表格并可选导出离线交互式 HTML 回放器。"""
    parser = argparse.ArgumentParser(description="Pure Pursuit 与 DWA 离线对比基准")
    parser.add_argument(
        "--html",
        default="",
        help="可选：导出零依赖离线交互式 HTML/Canvas 回放页面路径",
    )
    args = parser.parse_args()

    if args.html:
        from benchmark_viewer import export_html_viewer

        results, summaries, payload = run_benchmark_with_traces()
        out_path = export_html_viewer(payload, args.html)
        print(format_markdown_tables(results, summaries))
        print(f"\n已导出离线交互式回放器：{out_path}")
    else:
        results, summaries = run_benchmark()
        print(format_markdown_tables(results, summaries))


if __name__ == "__main__":
    main()
