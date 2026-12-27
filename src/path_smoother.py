"""纯 Python 路径平滑器（Path Smoother）与膨胀代价图构建辅助模块。

设计目标：
1. 零外部重依赖：仅使用 Python 标准库（math / dataclasses / time / typing），并复用
   src/dwa_local_planner.py 中的 Costmap2D、InflationConfig 与几何距离计算函数。
2. 多种平滑模式：支持梯度下降平滑（数据保真 + 二阶差分平滑 + 曲率惩罚 + 障碍/膨胀区排斥梯度）、
   自然三次样条重采样（cubic_spline），以及默认融合两者的 hybrid 模式。
3. 严格防碰撞回退校验：所有输出路径均按高密度步长逐段检查障碍物与代价地图膨胀区；
   一旦存在擦碰或越界风险，自动逐级衰减平滑权重或 100% 回退到原始安全路径，
   绝不把安全路径拉进障碍物或膨胀内切区。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

from dwa_local_planner import (
    DEFAULT_ORIGIN_X,
    DEFAULT_ORIGIN_Y,
    DEFAULT_RES,
    Costmap2D,
    InflationConfig,
    _clamp,
    _is_finite_pair,
    _min_surface_clearance,
    _parse_obstacles,
)

VALID_SMOOTH_MODES = ("gradient", "cubic_spline", "hybrid")


@dataclass(frozen=True)
class PathSmootherConfig:
    """路径平滑器配置参数。"""

    # 平滑模式："gradient"（梯度下降）/ "cubic_spline"（自然三次样条）/ "hybrid"（先梯度再样条）
    mode: str = "hybrid"

    # 预处理与样条输出重采样间距（m）
    resample_spacing: float = 0.22
    output_spacing: float = 0.16

    # 梯度下降各项权重（类比“用橡皮筋拉直折线，同时别拽离原路、别贴近墙壁”）
    weight_data: float = 0.28       # 数据保真项：把点拉向原折线位置
    weight_smooth: float = 0.50     # 平滑项：拉向左右邻居的中点，抹平折角
    weight_obstacle: float = 0.30   # 障碍/膨胀排斥梯度项：顺着代价下降方向推离障碍
    weight_curvature: float = 0.14  # 曲率约束项：对超过 max_curvature 的尖角加大拉直力度
    max_curvature: float = 1.60     # 1/m，软曲率上限（对应最小转弯半径约 0.625 m）

    # 梯度下降求解控制
    step_size: float = 0.45         # 单步更新缩放系数
    max_iters: int = 120            # 最大迭代次数
    tolerance: float = 1e-4         # 收敛判定：本轮最大单点位移小于该阈值（m）
    repulsion_band: float = 0.38    # m，几何障碍排斥作用带宽度（叠加在安全半径之外）

    # 防碰撞安全校验阈值（对齐 DWA 默认机器人半径）
    robot_radius: float = 0.17      # m，机器人等效半径
    safety_margin: float = 0.04     # m，几何障碍额外安全裕度
    collision_check_step: float = 0.025  # m，逐段防碰撞采样最大步长
    max_allowed_cost: float = 98.5  # 代价图禁行阈值（严禁踏入内切圆 99 与致死格 100）
    cost_repulsion_threshold: float = 4.0  # 代价图软代价开始产生排斥力的阈值

    # 回退重试参数
    fallback_attempts: int = 6      # 校验未过时二分衰减向原路径靠拢的最大次数


@dataclass(frozen=True)
class PathMetrics:
    """路径几何与安全性量化指标。"""

    num_points: int          # 路点数量
    length_m: float          # 路径总弧长（m）
    max_curvature: float     # 最大局部曲率（1/m，越大越急）
    mean_curvature: float    # 平均局部曲率（1/m）
    max_turn_angle_rad: float  # 最大相邻线段转折角（rad）
    min_clearance_m: float   # 沿线高密度采样的最小障碍物表面净距（m；无几何障碍时为 inf）
    max_cost: float          # 沿线高密度采样的最大栅格代价（无代价图时为 0.0）


@dataclass(frozen=True)
class SmoothResult:
    """路径平滑执行结果与回退诊断信息。"""

    path: list[tuple[float, float]]           # 最终安全可用的输出路径
    original_path: list[tuple[float, float]]  # 清洗后的原始输入路径
    status: str                               # SMOOTHED / FALLBACK_PARTIAL / FALLBACK_ORIGINAL / UNCHANGED_SHORT / EMPTY_PATH
    fallback_used: bool                       # 是否触发过防碰撞回退（含部分衰减与完全回退）
    iterations: int                           # 实际执行的梯度下降迭代轮数
    elapsed_ms: float                         # 平滑耗时（ms）
    before_metrics: PathMetrics               # 平滑前指标
    after_metrics: PathMetrics                # 平滑后指标
    message: str                              # 中文简要说明


def _validate_smoother_config(cfg: PathSmootherConfig) -> None:
    """校验 PathSmootherConfig 全部关键参数范围与有限性。"""
    if cfg.mode not in VALID_SMOOTH_MODES:
        raise ValueError(f"PathSmootherConfig.mode 必须为 {VALID_SMOOTH_MODES} 之一，收到：{cfg.mode!r}")

    numeric_fields = (
        cfg.resample_spacing,
        cfg.output_spacing,
        cfg.weight_data,
        cfg.weight_smooth,
        cfg.weight_obstacle,
        cfg.weight_curvature,
        cfg.max_curvature,
        cfg.step_size,
        cfg.tolerance,
        cfg.repulsion_band,
        cfg.robot_radius,
        cfg.safety_margin,
        cfg.collision_check_step,
        cfg.max_allowed_cost,
        cfg.cost_repulsion_threshold,
    )
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in numeric_fields):
        raise ValueError("PathSmootherConfig 数值参数必须为有限实数")

    if cfg.resample_spacing <= 0.0 or cfg.output_spacing <= 0.0:
        raise ValueError("PathSmootherConfig 重采样间距必须大于 0")
    if cfg.collision_check_step <= 0.0:
        raise ValueError("PathSmootherConfig.collision_check_step 必须大于 0")
    if (
        cfg.weight_data < 0.0
        or cfg.weight_smooth < 0.0
        or cfg.weight_obstacle < 0.0
        or cfg.weight_curvature < 0.0
    ):
        raise ValueError("PathSmootherConfig 各项权重不能为负数")
    if cfg.max_curvature <= 0.0:
        raise ValueError("PathSmootherConfig.max_curvature 必须大于 0")
    if cfg.step_size <= 0.0 or cfg.tolerance <= 0.0:
        raise ValueError("PathSmootherConfig.step_size 与 tolerance 必须大于 0")
    if cfg.robot_radius < 0.0 or cfg.safety_margin < 0.0 or cfg.repulsion_band < 0.0:
        raise ValueError("PathSmootherConfig 半径、安全裕度与排斥带宽度不能为负数")
    if cfg.max_allowed_cost <= 0.0:
        raise ValueError("PathSmootherConfig.max_allowed_cost 必须大于 0")
    if cfg.cost_repulsion_threshold < 0.0:
        raise ValueError("PathSmootherConfig.cost_repulsion_threshold 不能为负数")
    if isinstance(cfg.max_iters, bool) or cfg.max_iters < 0:
        raise ValueError("PathSmootherConfig.max_iters 必须为非负整数")
    if isinstance(cfg.fallback_attempts, bool) or cfg.fallback_attempts < 0:
        raise ValueError("PathSmootherConfig.fallback_attempts 必须为非负整数")


def _clean_path(path: Any) -> list[tuple[float, float]]:
    """清洗输入路径：过滤 None/字符串/NaN/Inf/畸形元素并合并连续重合点。"""
    if path is None or isinstance(path, (str, bytes)):
        return []
    try:
        iterator = iter(path)
    except TypeError:
        return []

    cleaned: list[tuple[float, float]] = []
    for item in iterator:
        if isinstance(item, (str, bytes)):
            continue
        try:
            if not _is_finite_pair(item):
                continue
            px, py = float(item[0]), float(item[1])
        except TypeError:
            continue
        if cleaned and math.hypot(px - cleaned[-1][0], py - cleaned[-1][1]) < 1e-6:
            continue
        cleaned.append((px, py))
    return cleaned


def _resample_polyline(
    path: list[tuple[float, float]],
    spacing: float,
) -> list[tuple[float, float]]:
    """按固定弧长间距对折线做线性均匀重采样，严格保留精确起点和终点。"""
    if len(path) < 2 or spacing <= 0.0:
        return list(path)
    cum_s: list[float] = [0.0]
    for k in range(1, len(path)):
        cum_s.append(cum_s[-1] + math.hypot(path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1]))
    total = cum_s[-1]
    if total < 1e-6:
        return [path[0], path[-1]]

    n_seg = max(1, int(math.ceil(total / spacing)))
    result: list[tuple[float, float]] = [path[0]]
    seg_idx = 0
    for k in range(1, n_seg):
        target_s = total * k / n_seg
        while seg_idx + 1 < len(cum_s) - 1 and cum_s[seg_idx + 1] < target_s:
            seg_idx += 1
        s0, s1 = cum_s[seg_idx], cum_s[seg_idx + 1]
        denom = s1 - s0
        t = 0.0 if denom <= 1e-12 else _clamp((target_s - s0) / denom, 0.0, 1.0)
        x0, y0 = path[seg_idx]
        x1, y1 = path[seg_idx + 1]
        result.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    result.append(path[-1])
    return result


def _menger_curvature(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    """计算连续三点构成的局部 Menger 曲率（1/m），即外接圆半径的倒数。"""
    a = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    b = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    c = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
    denom = a * b * c
    if denom <= 1e-12:
        return 0.0
    cross = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
    return (2.0 * cross) / denom


def _turn_angle(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    """计算相邻线段 p0->p1 与 p1->p2 的转向夹角（rad，[0, pi]）。"""
    ux, uy = p1[0] - p0[0], p1[1] - p0[1]
    vx, vy = p2[0] - p1[0], p2[1] - p1[1]
    nu = math.hypot(ux, uy)
    nv = math.hypot(vx, vy)
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    cos_val = _clamp((ux * vx + uy * vy) / (nu * nv), -1.0, 1.0)
    return math.acos(cos_val)


def _solve_natural_spline_1d(s: list[float], y: list[float]) -> tuple[list[float], list[float], list[float]]:
    """求解自然三次样条分段系数 (b, c, d)，仅使用纯 Python 追赶法（零 numpy 依赖）。

    每段 k 满足：S_k(t) = y[k] + b[k]*t + c[k]*t^2 + d[k]*t^3，其中 t = q - s[k]。
    """
    n = len(s)
    m = n - 1
    h = [s[k + 1] - s[k] for k in range(m)]

    # 构造内部节点三对角线性方程组 A * c_inner = rhs
    if n == 2:
        slope = (y[1] - y[0]) / max(h[0], 1e-12)
        return [slope], [0.0], [0.0]

    size = n - 2
    sub = [0.0] * size
    diag = [0.0] * size
    sup = [0.0] * size
    rhs = [0.0] * size
    for i in range(size):
        k = i + 1
        h_prev = max(h[k - 1], 1e-12)
        h_next = max(h[k], 1e-12)
        if i > 0:
            sub[i] = h_prev
        diag[i] = 2.0 * (h_prev + h_next)
        if i < size - 1:
            sup[i] = h_next
        rhs[i] = 3.0 * ((y[k + 1] - y[k]) / h_next - (y[k] - y[k - 1]) / h_prev)

    # Thomas 追赶法前向消元
    for i in range(1, size):
        pivot = diag[i - 1]
        if abs(pivot) <= 1e-12:
            # 病态间距时退化为分段线性
            return [(y[k + 1] - y[k]) / max(h[k], 1e-12) for k in range(m)], [0.0] * m, [0.0] * m
        factor = sub[i] / pivot
        diag[i] -= factor * sup[i - 1]
        rhs[i] -= factor * rhs[i - 1]

    c_full = [0.0] * n
    if abs(diag[-1]) <= 1e-12:
        return [(y[k + 1] - y[k]) / max(h[k], 1e-12) for k in range(m)], [0.0] * m, [0.0] * m
    c_full[n - 2] = rhs[-1] / diag[-1]
    for i in range(size - 2, -1, -1):
        c_full[i + 1] = (rhs[i] - sup[i] * c_full[i + 2]) / diag[i]

    b = [0.0] * m
    c = [0.0] * m
    d = [0.0] * m
    for k in range(m):
        hk = max(h[k], 1e-12)
        c[k] = c_full[k]
        d[k] = (c_full[k + 1] - c_full[k]) / (3.0 * hk)
        b[k] = (y[k + 1] - y[k]) / hk - hk * (2.0 * c_full[k] + c_full[k + 1]) / 3.0
    return b, c, d


def _natural_cubic_spline_resample(
    path: list[tuple[float, float]],
    spacing: float,
) -> list[tuple[float, float]]:
    """对控制点序列做弧长参数化自然三次样条插值并均匀重采样，保留精确起终点。"""
    if len(path) < 3 or spacing <= 0.0:
        return list(path)

    # 累计弦长严格递增，防止病态重复节点导致除零
    pts: list[tuple[float, float]] = [path[0]]
    s: list[float] = [0.0]
    for pt in path[1:]:
        ds = math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1])
        if ds > 1e-5:
            pts.append(pt)
            s.append(s[-1] + ds)
    if len(pts) < 3 or s[-1] <= 1e-6:
        return list(path)

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bx, cx, dx = _solve_natural_spline_1d(s, xs)
    by, cy, dy = _solve_natural_spline_1d(s, ys)

    total = s[-1]
    n_seg = max(2, int(math.ceil(total / spacing)))
    out: list[tuple[float, float]] = [pts[0]]
    k = 0
    for idx in range(1, n_seg):
        q = total * idx / n_seg
        while k + 1 < len(s) - 1 and s[k + 1] < q:
            k += 1
        t = q - s[k]
        px = xs[k] + bx[k] * t + cx[k] * t * t + dx[k] * t * t * t
        py = ys[k] + by[k] * t + cy[k] * t * t + dy[k] * t * t * t
        if not (math.isfinite(px) and math.isfinite(py)):
            return list(path)
        out.append((px, py))
    out.append(pts[-1])
    return out


def _effective_check_step(
    cfg: PathSmootherConfig,
    costmap: Costmap2D | None,
) -> float:
    """确定防碰撞采样步长：若提供代价图则不超过半个栅格分辨率。"""
    step = cfg.collision_check_step
    if costmap is not None:
        step = min(step, max(1e-3, costmap.resolution * 0.5))
    return step


def _sample_segment_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    max_step: float,
) -> list[tuple[float, float]]:
    """按 max_step 对单条线段做稠密均匀采样（含首尾端点）。"""
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(1, int(math.ceil(dist / max(1e-4, max_step))))
    return [
        (p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n)
        for k in range(n + 1)
    ]


def _is_point_safe(
    px: float,
    py: float,
    cfg: PathSmootherConfig,
    costmap: Costmap2D | None,
    points: list[tuple[float, float]],
    circles: list[tuple[float, float, float]],
    boxes: list[tuple[float, float, float, float]],
) -> bool:
    """检查单个二维点是否同时满足代价图禁行上限与几何安全净距约束。"""
    if not (math.isfinite(px) and math.isfinite(py)):
        return False
    if costmap is not None and costmap.get_cost(px, py) >= cfg.max_allowed_cost:
        return False
    if points or circles or boxes:
        clr = _min_surface_clearance(px, py, cfg.robot_radius, points, circles, boxes)
        if clr <= cfg.safety_margin:
            return False
    return True


def _is_segment_safe(
    p0: tuple[float, float],
    p1: tuple[float, float],
    cfg: PathSmootherConfig,
    costmap: Costmap2D | None,
    points: list[tuple[float, float]],
    circles: list[tuple[float, float, float]],
    boxes: list[tuple[float, float, float, float]],
) -> bool:
    """高密度逐点校验整条线段是否绝不穿过障碍或膨胀禁行区。"""
    step = _effective_check_step(cfg, costmap)
    for px, py in _sample_segment_points(p0, p1, step):
        if not _is_point_safe(px, py, cfg, costmap, points, circles, boxes):
            return False
    return True


def _is_path_safe(
    path: list[tuple[float, float]],
    cfg: PathSmootherConfig,
    costmap: Costmap2D | None,
    points: list[tuple[float, float]],
    circles: list[tuple[float, float, float]],
    boxes: list[tuple[float, float, float, float]],
) -> bool:
    """高密度逐段校验整条路径是否安全。"""
    if not path:
        return False
    if len(path) == 1:
        return _is_point_safe(path[0][0], path[0][1], cfg, costmap, points, circles, boxes)
    for k in range(len(path) - 1):
        if not _is_segment_safe(path[k], path[k + 1], cfg, costmap, points, circles, boxes):
            return False
    return True


def _obstacle_repulsion_grad(
    px: float,
    py: float,
    cfg: PathSmootherConfig,
    costmap: Costmap2D | None,
    points: list[tuple[float, float]],
    circles: list[tuple[float, float, float]],
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """计算 (px, py) 处远离代价图膨胀区与几何障碍的合成排斥推力向量。"""
    fx = 0.0
    fy = 0.0

    # 1) 代价地图膨胀梯度排斥：顺着代价下降方向（负梯度）推离高代价带
    if costmap is not None:
        h = max(0.01, costmap.resolution)
        c_here = costmap.get_cost(px, py)
        c_xp = costmap.get_cost(px + h, py)
        c_xm = costmap.get_cost(px - h, py)
        c_yp = costmap.get_cost(px, py + h)
        c_ym = costmap.get_cost(px, py - h)
        local_max = max(c_here, c_xp, c_xm, c_yp, c_ym)
        if local_max > cfg.cost_repulsion_threshold:
            gx = (c_xp - c_xm) / (2.0 * costmap.soft_cost_scale)
            gy = (c_yp - c_ym) / (2.0 * costmap.soft_cost_scale)
            # 当处于高代价平台或接近致死带时，归一化梯度保证仍有温和推力
            gnorm = math.hypot(gx, gy)
            if gnorm > 1e-6:
                gain = _clamp(local_max / costmap.soft_cost_scale, 0.15, 1.0)
                fx -= (gx / gnorm) * gain
                fy -= (gy / gnorm) * gain

    # 2) 几何障碍表面排斥力（点、圆、AABB 盒）
    safe_r = cfg.robot_radius + cfg.safety_margin + cfg.repulsion_band
    if points or circles or boxes:
        for ox, oy in points:
            dx, dy = px - ox, py - oy
            dist = math.hypot(dx, dy)
            if 1e-6 < dist < safe_r:
                mag = (safe_r - dist) / max(cfg.repulsion_band, 0.05)
                mag = _clamp(mag, 0.0, 1.0)
                fx += (dx / dist) * mag
                fy += (dy / dist) * mag
        for ox, oy, rad in circles:
            dx, dy = px - ox, py - oy
            dist = math.hypot(dx, dy)
            eff_safe = rad + safe_r
            if 1e-6 < dist < eff_safe:
                mag = (eff_safe - dist) / max(cfg.repulsion_band, 0.05)
                mag = _clamp(mag, 0.0, 1.0)
                fx += (dx / dist) * mag
                fy += (dy / dist) * mag
        for x0, x1, y0, y1 in boxes:
            cx = _clamp(px, x0, x1)
            cy = _clamp(py, y0, y1)
            dx, dy = px - cx, py - cy
            dist = math.hypot(dx, dy)
            if 1e-6 < dist < safe_r:
                mag = (safe_r - dist) / max(cfg.repulsion_band, 0.05)
                mag = _clamp(mag, 0.0, 1.0)
                fx += (dx / dist) * mag
                fy += (dy / dist) * mag

    norm = math.hypot(fx, fy)
    if norm > 1.0:
        fx /= norm
        fy /= norm
    return fx, fy


def compute_path_metrics(
    path: Sequence[Sequence[float]] | None,
    *,
    costmap: Costmap2D | None = None,
    obstacles: Any = None,
    robot_radius: float = 0.17,
    sample_step: float = 0.025,
) -> PathMetrics:
    """统计路径总长、最大/平均曲率、最大转折角、最小障碍净距与最大栅格代价。"""
    pts = _clean_path(path)
    if not pts:
        return PathMetrics(
            num_points=0,
            length_m=0.0,
            max_curvature=0.0,
            mean_curvature=0.0,
            max_turn_angle_rad=0.0,
            min_clearance_m=math.inf,
            max_cost=0.0,
        )

    length_m = 0.0
    for k in range(1, len(pts)):
        length_m += math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1])

    curvatures: list[float] = []
    max_turn = 0.0
    for k in range(1, len(pts) - 1):
        curvatures.append(_menger_curvature(pts[k - 1], pts[k], pts[k + 1]))
        ang = _turn_angle(pts[k - 1], pts[k], pts[k + 1])
        if ang > max_turn:
            max_turn = ang

    max_k = max(curvatures) if curvatures else 0.0
    mean_k = (sum(curvatures) / len(curvatures)) if curvatures else 0.0

    # 支持直接将 Costmap2D 传给 obstacles 槽位
    active_cm = costmap
    geo_obs = obstacles
    if isinstance(obstacles, Costmap2D):
        active_cm = obstacles
        geo_obs = None
    points, circles, boxes = _parse_obstacles(geo_obs)
    has_geo = bool(points or circles or boxes)

    min_clr = math.inf
    max_cost = 0.0
    eff_step = sample_step if active_cm is None else min(sample_step, max(1e-3, active_cm.resolution * 0.5))

    def _inspect_pt(px: float, py: float) -> None:
        nonlocal min_clr, max_cost
        if has_geo:
            d = _min_surface_clearance(px, py, robot_radius, points, circles, boxes)
            if d < min_clr:
                min_clr = d
        if active_cm is not None:
            c = active_cm.get_cost(px, py)
            if c > max_cost:
                max_cost = c

    if len(pts) == 1:
        _inspect_pt(pts[0][0], pts[0][1])
    else:
        for k in range(len(pts) - 1):
            for px, py in _sample_segment_points(pts[k], pts[k + 1], eff_step):
                _inspect_pt(px, py)

    return PathMetrics(
        num_points=len(pts),
        length_m=length_m,
        max_curvature=max_k,
        mean_curvature=mean_k,
        max_turn_angle_rad=max_turn,
        min_clearance_m=min_clr,
        max_cost=max_cost,
    )


def build_inflated_costmap(
    obstacles: Any,
    *,
    width: int = 160,
    height: int = 160,
    origin_x: float = DEFAULT_ORIGIN_X,
    origin_y: float = DEFAULT_ORIGIN_Y,
    resolution: float = DEFAULT_RES,
    lethal_cost: float = 100.0,
    inflation: InflationConfig | None = None,
) -> Costmap2D:
    """便捷函数：将几何障碍或现有 Costmap2D 构建为带指数衰减膨胀层的代价地图。"""
    eff_inf = inflation if inflation is not None else InflationConfig()
    if isinstance(obstacles, Costmap2D):
        return obstacles.apply_inflation(eff_inf)
    return Costmap2D.from_obstacles(
        obstacles,
        width=width,
        height=height,
        origin_x=origin_x,
        origin_y=origin_y,
        resolution=resolution,
        lethal_cost=lethal_cost,
        inflation=eff_inf,
    )


class PathSmoother:
    """带膨胀层排斥与严格防碰撞回退的纯 Python 路径平滑器。"""

    def __init__(self, config: PathSmootherConfig | None = None) -> None:
        cfg = config if config is not None else PathSmootherConfig()
        _validate_smoother_config(cfg)
        self.cfg = cfg

    def _run_gradient_descent(
        self,
        anchor: list[tuple[float, float]],
        costmap: Costmap2D | None,
        points: list[tuple[float, float]],
        circles: list[tuple[float, float, float]],
        boxes: list[tuple[float, float, float, float]],
    ) -> tuple[list[tuple[float, float]], int]:
        """执行带单步防穿墙守卫的梯度下降平滑，返回 (平滑点列, 迭代轮数)。"""
        cfg = self.cfg
        n = len(anchor)
        if n < 3 or cfg.max_iters <= 0:
            return list(anchor), 0

        cur = list(anchor)
        max_step = max(0.04, cfg.resample_spacing * 0.5)
        iters_done = 0

        for it in range(cfg.max_iters):
            iters_done = it + 1
            max_move = 0.0
            for i in range(1, n - 1):
                ox, oy = anchor[i]
                cx, cy = cur[i]
                px_prev, py_prev = cur[i - 1]
                px_next, py_next = cur[i + 1]

                # 1) 数据保真项
                fx = cfg.weight_data * (ox - cx)
                fy = cfg.weight_data * (oy - cy)

                # 2) 二阶差分平滑项（指向前后邻居中点）
                mid_x = 0.5 * (px_prev + px_next)
                mid_y = 0.5 * (py_prev + py_next)
                fx += cfg.weight_smooth * (px_prev + px_next - 2.0 * cx)
                fy += cfg.weight_smooth * (py_prev + py_next - 2.0 * cy)

                # 3) 曲率软上限约束：超限弯角额外加大向中点收拢力度
                if cfg.weight_curvature > 0.0:
                    kappa = _menger_curvature(cur[i - 1], cur[i], cur[i + 1])
                    if kappa > cfg.max_curvature:
                        excess = _clamp((kappa - cfg.max_curvature) / cfg.max_curvature, 0.0, 2.0)
                        fx += cfg.weight_curvature * excess * (mid_x - cx)
                        fy += cfg.weight_curvature * excess * (mid_y - cy)

                # 4) 膨胀代价图梯度 + 几何障碍排斥力
                if cfg.weight_obstacle > 0.0 and (costmap is not None or points or circles or boxes):
                    rx, ry = _obstacle_repulsion_grad(cx, cy, cfg, costmap, points, circles, boxes)
                    scale = max(0.05, cfg.resample_spacing)
                    fx += cfg.weight_obstacle * rx * scale
                    fy += cfg.weight_obstacle * ry * scale

                dx = cfg.step_size * fx
                dy = cfg.step_size * fy
                step_len = math.hypot(dx, dy)
                if step_len > max_step:
                    dx = dx * max_step / step_len
                    dy = dy * max_step / step_len

                if not (math.isfinite(dx) and math.isfinite(dy)):
                    continue

                # 逐点守卫：若新点及相邻线段越入障碍或内切膨胀区，逐半步回退至安全位置
                cur_safe = _is_segment_safe(
                    cur[i - 1], cur[i], cfg, costmap, points, circles, boxes
                ) and _is_segment_safe(
                    cur[i], cur[i + 1], cfg, costmap, points, circles, boxes
                )
                accepted = False
                for alpha in (1.0, 0.5, 0.25):
                    cand = (cx + alpha * dx, cy + alpha * dy)
                    if not cur_safe:
                        # 原点本就不安全时，只允许朝代价/净距改善的方向微移
                        break
                    if _is_segment_safe(
                        cur[i - 1], cand, cfg, costmap, points, circles, boxes
                    ) and _is_segment_safe(
                        cand, cur[i + 1], cfg, costmap, points, circles, boxes
                    ):
                        move = math.hypot(cand[0] - cx, cand[1] - cy)
                        cur[i] = cand
                        if move > max_move:
                            max_move = move
                        accepted = True
                        break
                if not accepted:
                    continue

            if max_move < cfg.tolerance:
                break
        return cur, iters_done

    def _blend_paths(
        self,
        base: list[tuple[float, float]],
        target: list[tuple[float, float]],
        alpha: float,
    ) -> list[tuple[float, float]]:
        """将 target 按权重 alpha 线性插值回退向 base（要求两者弧长对齐重采样）。"""
        ref_b = _resample_polyline(base, self.cfg.output_spacing)
        n = len(ref_b)
        # 按索引比例采样 target，保持精确起终点
        if n < 2 or len(target) < 2:
            return list(base)
        cum_t = [0.0]
        for k in range(1, len(target)):
            cum_t.append(cum_t[-1] + math.hypot(target[k][0] - target[k - 1][0], target[k][1] - target[k - 1][1]))
        total_t = cum_t[-1]
        if total_t <= 1e-6:
            return list(base)

        blended: list[tuple[float, float]] = [base[0]]
        seg = 0
        for idx in range(1, n - 1):
            s_q = total_t * idx / (n - 1)
            while seg + 1 < len(cum_t) - 1 and cum_t[seg + 1] < s_q:
                seg += 1
            denom = cum_t[seg + 1] - cum_t[seg]
            t = 0.0 if denom <= 1e-12 else _clamp((s_q - cum_t[seg]) / denom, 0.0, 1.0)
            tx = target[seg][0] + (target[seg + 1][0] - target[seg][0]) * t
            ty = target[seg][1] + (target[seg + 1][1] - target[seg][1]) * t
            bx, by = ref_b[idx]
            blended.append((bx + alpha * (tx - bx), by + alpha * (ty - by)))
        blended.append(base[-1])
        return blended

    def smooth(
        self,
        path: Sequence[Sequence[float]] | None,
        *,
        costmap: Costmap2D | None = None,
        obstacles: Any = None,
    ) -> SmoothResult:
        """执行路径平滑并做全路径防碰撞回退校验。

        返回 SmoothResult，其中 path 保证绝不会将原本安全的路径拉进障碍物或膨胀内切区。
        """
        t0 = time.perf_counter()
        cfg = self.cfg

        # 支持直接将 Costmap2D 传给 obstacles 槽位
        active_cm = costmap
        geo_obs = obstacles
        if isinstance(obstacles, Costmap2D):
            active_cm = obstacles
            geo_obs = None
        points, circles, boxes = _parse_obstacles(geo_obs)

        orig = _clean_path(path)
        if not orig:
            empty_m = compute_path_metrics([], costmap=active_cm, obstacles=geo_obs, robot_radius=cfg.robot_radius)
            return SmoothResult(
                path=[],
                original_path=[],
                status="EMPTY_PATH",
                fallback_used=False,
                iterations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                before_metrics=empty_m,
                after_metrics=empty_m,
                message="输入路径为空或全部为非法坐标，已安全返回空路径。",
            )

        before_m = compute_path_metrics(
            orig,
            costmap=active_cm,
            obstacles=geo_obs,
            robot_radius=cfg.robot_radius,
            sample_step=cfg.collision_check_step,
        )
        if len(orig) < 3:
            return SmoothResult(
                path=list(orig),
                original_path=orig,
                status="UNCHANGED_SHORT",
                fallback_used=False,
                iterations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                before_metrics=before_m,
                after_metrics=before_m,
                message="路径点数少于 3，无需平滑，原样保留。",
            )

        orig_safe = _is_path_safe(orig, cfg, active_cm, points, circles, boxes)
        if not orig_safe:
            # 原始路径本身已穿过障碍/禁行区（如死胡同穿墙测试），绝不强行平滑制造假安全
            return SmoothResult(
                path=list(orig),
                original_path=orig,
                status="FALLBACK_ORIGINAL",
                fallback_used=True,
                iterations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                before_metrics=before_m,
                after_metrics=before_m,
                message="原始路径已侵入障碍或膨胀禁行区，触发安全保护原样回退。",
            )

        anchor = _resample_polyline(orig, cfg.resample_spacing)
        iters_done = 0
        grad_path = anchor

        if cfg.mode in ("gradient", "hybrid"):
            grad_path, iters_done = self._run_gradient_descent(anchor, active_cm, points, circles, boxes)

        if cfg.mode == "gradient":
            candidate = grad_path
        elif cfg.mode == "cubic_spline":
            candidate = _natural_cubic_spline_resample(orig, cfg.output_spacing)
        else:
            candidate = _natural_cubic_spline_resample(grad_path, cfg.output_spacing)

        # 首选完整候选路径校验
        if _is_path_safe(candidate, cfg, active_cm, points, circles, boxes):
            after_m = compute_path_metrics(
                candidate,
                costmap=active_cm,
                obstacles=geo_obs,
                robot_radius=cfg.robot_radius,
                sample_step=cfg.collision_check_step,
            )
            return SmoothResult(
                path=candidate,
                original_path=orig,
                status="SMOOTHED",
                fallback_used=False,
                iterations=iters_done,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                before_metrics=before_m,
                after_metrics=after_m,
                message="平滑成功且通过全路径高密度防碰撞校验。",
            )

        # 若样条过冲触碰膨胀区，hybrid 模式下优先退回无过冲的梯度下降结果
        if cfg.mode == "hybrid" and _is_path_safe(grad_path, cfg, active_cm, points, circles, boxes):
            after_m = compute_path_metrics(
                grad_path,
                costmap=active_cm,
                obstacles=geo_obs,
                robot_radius=cfg.robot_radius,
                sample_step=cfg.collision_check_step,
            )
            return SmoothResult(
                path=grad_path,
                original_path=orig,
                status="FALLBACK_PARTIAL",
                fallback_used=True,
                iterations=iters_done,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                before_metrics=before_m,
                after_metrics=after_m,
                message="三次样条重采样存在轻微膨胀越界，已安全退回梯度下降平滑路径。",
            )

        # 二分衰减平滑幅度向原始安全路径靠拢，保留尽可能多的安全平滑收益
        alpha = 0.5
        for _ in range(cfg.fallback_attempts):
            blended = self._blend_paths(orig, candidate, alpha)
            if _is_path_safe(blended, cfg, active_cm, points, circles, boxes):
                after_m = compute_path_metrics(
                    blended,
                    costmap=active_cm,
                    obstacles=geo_obs,
                    robot_radius=cfg.robot_radius,
                    sample_step=cfg.collision_check_step,
                )
                return SmoothResult(
                    path=blended,
                    original_path=orig,
                    status="FALLBACK_PARTIAL",
                    fallback_used=True,
                    iterations=iters_done,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    before_metrics=before_m,
                    after_metrics=after_m,
                    message=f"平滑候选存在碰撞风险，已按系数 {alpha:.3f} 二分回退至安全折中路径。",
                )
            alpha *= 0.5

        # 最终兜底：100% 原样返回原始安全路径
        return SmoothResult(
            path=list(orig),
            original_path=orig,
            status="FALLBACK_ORIGINAL",
            fallback_used=True,
            iterations=iters_done,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            before_metrics=before_m,
            after_metrics=before_m,
            message="所有平滑衰减候选均未通过安全校验，已 100% 原样回退至原始安全路径。",
        )


def smooth_path(
    path: Sequence[Sequence[float]] | None,
    *,
    costmap: Costmap2D | None = None,
    obstacles: Any = None,
    config: PathSmootherConfig | None = None,
) -> SmoothResult:
    """便捷函数：使用默认或指定配置执行带防碰撞回退的路径平滑。"""
    return PathSmoother(config).smooth(path, costmap=costmap, obstacles=obstacles)
