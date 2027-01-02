"""动态移动障碍物（恒速行人 / 往返行人）环境建模模块。

设计目标：
1. 零外部重依赖：仅使用 Python 标准库（dataclasses / math / typing），可直接嵌入
   离线基准、pytest 单元测试与 ROS2 仿真节点。
2. 运动模式：
   - constant_velocity：沿给定速度向量 (vx, vy) 匀速移动，支持可选房间边界弹性反弹；
   - ping_pong：在起终点 start ↔ end 之间按恒定速率往返行走（支持相位偏移与端点停顿）。
3. 接口兼容：既可输出静态兼容圆 (x, y, r) 供 DWA / Costmap2D 直接消费，
   也可输出带瞬时观测速度的 (x, y, r, vx, vy) 供 MPPI 等动态预测控制器做因果外推
   （控制器仅获知当前时刻状态，严禁偷看未来真实轨迹）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

VALID_DYNAMIC_MODES = ("constant_velocity", "ping_pong")

# 默认室内边界（对齐 src/ros_nav_sim.py 与 src/benchmark_planners.py 中 ROOM_HALF=4.0）
DEFAULT_BOUNDS: tuple[float, float, float, float] = (-3.75, 3.75, -3.75, 3.75)


def _is_finite_number(val: Any) -> bool:
    """检查是否为合法有限实数（排除 bool）。"""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _reflect_1d(
    pos0: float,
    vel: float,
    t: float,
    lo: float,
    hi: float,
) -> tuple[float, float]:
    """一维恒速运动在闭区间 [lo, hi] 内做镜面弹性反弹，返回 (位置, 速度)。"""
    span = hi - lo
    if span <= 1e-9 or abs(vel) <= 1e-12:
        clamped = min(hi, max(lo, pos0))
        return clamped, 0.0 if abs(vel) <= 1e-12 else vel

    period = 2.0 * span
    rel = (pos0 - lo) + vel * t
    mod = rel % period
    if mod <= span:
        return lo + mod, abs(vel)
    return hi - (mod - span), -abs(vel)


@dataclass(frozen=True)
class DynamicObstacle:
    """单个动态圆形障碍物（行人/移动家具）的参数化定义。"""

    obs_id: str
    mode: str = "ping_pong"
    start: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.22
    # ping_pong 模式参数
    end: tuple[float, float] | None = None
    speed: float = 0.50
    dwell_s: float = 0.0
    # constant_velocity 模式参数
    velocity: tuple[float, float] = (0.0, 0.0)
    bounds: tuple[float, float, float, float] | None = DEFAULT_BOUNDS
    bounce: bool = True
    # 通用时间相位偏移（s）
    phase_offset_s: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_DYNAMIC_MODES:
            raise ValueError(
                f"DynamicObstacle.mode 必须为 {VALID_DYNAMIC_MODES} 之一，收到：{self.mode!r}"
            )
        if not self.obs_id or not isinstance(self.obs_id, str):
            raise ValueError("DynamicObstacle.obs_id 必须为非空字符串")
        if len(self.start) != 2 or not all(_is_finite_number(v) for v in self.start):
            raise ValueError("DynamicObstacle.start 必须为包含 2 个有限实数的坐标")
        if not _is_finite_number(self.radius) or float(self.radius) <= 0.0:
            raise ValueError("DynamicObstacle.radius 必须为大于 0 的有限实数")
        if not _is_finite_number(self.phase_offset_s):
            raise ValueError("DynamicObstacle.phase_offset_s 必须为有限实数")
        if not _is_finite_number(self.dwell_s) or float(self.dwell_s) < 0.0:
            raise ValueError("DynamicObstacle.dwell_s 必须为非负有限实数")

        if self.mode == "ping_pong":
            if self.end is None or len(self.end) != 2 or not all(_is_finite_number(v) for v in self.end):
                raise ValueError("ping_pong 模式必须提供合法二维终点 end")
            if not _is_finite_number(self.speed) or float(self.speed) < 0.0:
                raise ValueError("ping_pong 模式 speed 必须为非负有限实数")
        else:
            if len(self.velocity) != 2 or not all(_is_finite_number(v) for v in self.velocity):
                raise ValueError("constant_velocity 模式 velocity 必须为 2 个有限实数")
            if self.bounds is not None:
                if len(self.bounds) != 4 or not all(_is_finite_number(v) for v in self.bounds):
                    raise ValueError("DynamicObstacle.bounds 必须为 (xmin, xmax, ymin, ymax)")
                x0, x1, y0, y1 = (float(v) for v in self.bounds)
                if x0 >= x1 or y0 >= y1:
                    raise ValueError("DynamicObstacle.bounds 必须满足 xmin < xmax 且 ymin < ymax")

    def state_at(self, t: float) -> tuple[float, float, float, float]:
        """计算仿真时刻 t 的瞬时位置与速度 (x, y, vx, vy)。"""
        if not _is_finite_number(t):
            raise ValueError("查询时刻 t 必须为有限实数")
        tau = float(t) + float(self.phase_offset_s)
        sx, sy = float(self.start[0]), float(self.start[1])

        if self.mode == "constant_velocity":
            vx, vy = float(self.velocity[0]), float(self.velocity[1])
            if not self.bounce or self.bounds is None:
                return (sx + vx * tau, sy + vy * tau, vx, vy)
            x0, x1, y0, y1 = (float(v) for v in self.bounds)
            rad = float(self.radius)
            # 按障碍物自身半径内缩反弹边界，避免圆体穿出墙壁
            lo_x, hi_x = (x0 + rad, x1 - rad) if (x1 - x0) > 2.0 * rad else (x0, x1)
            lo_y, hi_y = (y0 + rad, y1 - rad) if (y1 - y0) > 2.0 * rad else (y0, y1)
            px, rvx = _reflect_1d(sx, vx, tau, lo_x, hi_x)
            py, rvy = _reflect_1d(sy, vy, tau, lo_y, hi_y)
            return (px, py, rvx, rvy)

        # ping_pong 往返行人模式（支持两端 dwell_s 短暂停留）
        assert self.end is not None
        ex, ey = float(self.end[0]), float(self.end[1])
        dx, dy = ex - sx, ey - sy
        dist = math.hypot(dx, dy)
        spd = float(self.speed)
        if dist <= 1e-9 or spd <= 1e-12:
            return (sx, sy, 0.0, 0.0)

        ux, uy = dx / dist, dy / dist
        leg_s = dist / spd
        dwell = float(self.dwell_s)
        half_period = leg_s + dwell
        period = 2.0 * half_period
        phase = tau % period

        if phase < leg_s:
            frac = phase / leg_s
            return (sx + dx * frac, sy + dy * frac, ux * spd, uy * spd)
        if phase < half_period:
            return (ex, ey, 0.0, 0.0)
        back_phase = phase - half_period
        if back_phase < leg_s:
            frac = back_phase / leg_s
            return (ex - dx * frac, ey - dy * frac, -ux * spd, -uy * spd)
        return (sx, sy, 0.0, 0.0)

    def circle_at(self, t: float) -> tuple[float, float, float]:
        """返回与 DWA / Costmap2D 兼容的圆形障碍 (x, y, radius)。"""
        x, y, _, _ = self.state_at(t)
        return (x, y, float(self.radius))

    def dynamic_tuple_at(self, t: float) -> tuple[float, float, float, float, float]:
        """返回带瞬时速度观测的五元组 (x, y, radius, vx, vy)。"""
        x, y, vx, vy = self.state_at(t)
        return (x, y, float(self.radius), vx, vy)

    def predict_constant_velocity(
        self,
        t0: float,
        dt: float,
        steps: int,
    ) -> list[tuple[float, float]]:
        """基于 t0 瞬时观测速度做因果恒速外推（供规划器预测，不偷看未来折返）。"""
        if steps < 0 or not _is_finite_number(dt) or float(dt) < 0.0:
            raise ValueError("predict_constant_velocity 需要非负 steps 与 dt")
        x, y, vx, vy = self.state_at(t0)
        return [(x + vx * k * float(dt), y + vy * k * float(dt)) for k in range(1, steps + 1)]


class DynamicObstacleEnv:
    """组合静态障碍与多个动态行人的轻量化环境封装。"""

    def __init__(
        self,
        static_obstacles: Sequence[Any] = (),
        dynamic_obstacles: Sequence[DynamicObstacle] = (),
    ) -> None:
        self.static_obstacles: tuple[Any, ...] = tuple(static_obstacles)
        self.dynamic_obstacles: tuple[DynamicObstacle, ...] = tuple(dynamic_obstacles)

    def obstacles_at(self, t: float) -> list[Any]:
        """返回时刻 t 的全部障碍（静态 + 动态圆三元组），兼容 DWA/Costmap2D。"""
        out: list[Any] = list(self.static_obstacles)
        for obs in self.dynamic_obstacles:
            out.append(obs.circle_at(t))
        return out

    def dynamic_states_at(self, t: float) -> list[tuple[float, float, float, float, float]]:
        """返回时刻 t 全部动态行人的瞬时观测五元组 (x, y, r, vx, vy)。"""
        return [obs.dynamic_tuple_at(t) for obs in self.dynamic_obstacles]

    def planning_obstacles_at(self, t: float) -> list[Any]:
        """返回包含静态几何体与动态速度五元组的障碍列表，供 MPPI 因果外推使用。"""
        out: list[Any] = list(self.static_obstacles)
        for obs in self.dynamic_obstacles:
            out.append(obs.dynamic_tuple_at(t))
        return out


def make_line_path(
    start: tuple[float, float],
    end: tuple[float, float],
    spacing: float = 0.25,
) -> list[tuple[float, float]]:
    """按固定间距生成两点之间的均匀折线路径。"""
    dist = math.hypot(end[0] - start[0], end[1] - start[1])
    n = max(1, int(math.ceil(dist / max(spacing, 1e-3))))
    return [
        (
            start[0] + (end[0] - start[0]) * k / n,
            start[1] + (end[1] - start[1]) * k / n,
        )
        for k in range(n + 1)
    ]


@dataclass(frozen=True)
class DynamicScenario:
    """面向 v3 动态避障基准的完整场景定义。"""

    name: str
    description: str
    description_en: str
    start: tuple[float, float, float]
    path: list[tuple[float, float]]
    env: DynamicObstacleEnv
    wall_boxes: tuple[tuple[float, float, float, float], ...]
    costmap_id: str = "walls_only"
    max_steps: int = 220

    @property
    def static_obstacles(self) -> tuple[Any, ...]:
        """返回场景静态先验障碍列表。"""
        return self.env.static_obstacles

    def obstacles_at(self, t: float) -> list[Any]:
        """返回时刻 t 供 DWA/纯几何控制器使用的障碍列表。"""
        return self.env.obstacles_at(t)

    def planning_obstacles_at(self, t: float) -> list[Any]:
        """返回时刻 t 供动态预测控制器（MPPI）使用的瞬时带速度障碍列表。"""
        return self.env.planning_obstacles_at(t)

    def dynamic_states_at(self, t: float) -> list[tuple[float, float, float, float, float]]:
        """返回时刻 t 所有动态行人的瞬时状态。"""
        return self.env.dynamic_states_at(t)

    def as_obstacle_fn(self) -> Callable[[float], list[Any]]:
        """返回兼容 benchmark_planners.BenchmarkScenario 的回调函数。"""
        return self.env.obstacles_at


def build_default_room_walls(room_half: float = 4.0) -> tuple[tuple[float, float, float, float], ...]:
    """构建标准 8m x 8m 房间四面墙体 AABB 盒。"""
    t = 0.12
    h = float(room_half)
    return (
        (-h - t, h + t, h, h + t),      # 北墙
        (-h - t, h + t, -h - t, -h),    # 南墙
        (h, h + t, -h, h),              # 东墙
        (-h - t, -h, -h, h),            # 西墙
    )


def build_default_furniture() -> tuple[tuple[float, float, float, float], ...]:
    """构建与 ros_nav_sim 布局一致的室内静态家具 AABB 障碍。"""
    return (
        (-1.15, 1.15, 2.85, 3.75),      # 沙发底座
        (-1.15, 1.15, 3.60, 3.76),      # 沙发靠背
        (-0.80, 0.80, 0.875, 1.725),    # 茶几
        (-2.61, -1.99, 0.99, 1.61),     # 左侧椅子
        (1.99, 2.61, 0.99, 1.61),       # 右侧椅子
        (2.84, 3.36, -2.86, -2.34),     # 花盆
        (-3.675, -3.125, -1.05, 1.05),  # 电视柜
        (1.50, 2.90, 3.15, 3.55),       # 书架
    )


def build_dynamic_scenarios() -> list[DynamicScenario]:
    """构建 8 个覆盖恒速/往返行人、对向迎面、双人错峰与家具动态人群的 v3 基准场景。"""
    walls = build_default_room_walls(4.0)
    furniture = build_default_furniture()
    room_static = walls + furniture

    l_turn_path = (
        make_line_path((-0.60, 0.00), (1.40, 0.00))
        + make_line_path((1.40, 0.00), (1.40, 2.10))[1:]
    )
    furniture_path = (
        make_line_path((-1.55, -1.20), (-1.45, 0.20))
        + make_line_path((-1.45, 0.20), (1.35, 0.20))[1:]
        + make_line_path((1.35, 0.20), (1.50, 1.35))[1:]
    )
    s_curve_path = (
        make_line_path((-2.60, -0.80), (-0.80, -0.80))
        + make_line_path((-0.80, -0.80), (0.80, 0.80))[1:]
        + make_line_path((0.80, 0.80), (2.60, 0.80))[1:]
    )

    return [
        DynamicScenario(
            name="ped_crossing_pingpong",
            description="单个往返行人横向匀速穿越主通道",
            description_en="Single ping-pong pedestrian crossing main corridor",
            start=(-0.60, 0.0, 0.0),
            path=make_line_path((-0.60, 0.0), (3.10, 0.0)),
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_cross_1",
                        mode="ping_pong",
                        start=(1.35, -1.05),
                        end=(1.35, 1.05),
                        speed=0.58,
                        radius=0.22,
                    )
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
        ),
        DynamicScenario(
            name="ped_headon_constvel",
            description="恒速行人沿主航线迎面逼近并弹性反弹",
            description_en="Constant-velocity pedestrian approaching head-on with wall bounce",
            start=(-1.60, 0.0, 0.0),
            path=make_line_path((-1.60, 0.0), (2.80, 0.0)),
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_headon_1",
                        mode="constant_velocity",
                        start=(2.20, 0.04),
                        velocity=(-0.48, 0.0),
                        radius=0.22,
                        bounds=(-3.75, 3.75, -3.75, 3.75),
                        bounce=True,
                    )
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
        ),
        DynamicScenario(
            name="dual_pingpong_corridor",
            description="双名往返行人错峰横向横穿走廊",
            description_en="Two staggered ping-pong pedestrians crossing corridor",
            start=(-2.40, 0.0, 0.0),
            path=make_line_path((-2.40, 0.0), (2.90, 0.0)),
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_pp_1",
                        mode="ping_pong",
                        start=(-0.30, -1.25),
                        end=(-0.30, 1.25),
                        speed=0.55,
                        radius=0.22,
                        phase_offset_s=0.6,
                    ),
                    DynamicObstacle(
                        obs_id="ped_pp_2",
                        mode="ping_pong",
                        start=(1.35, 1.20),
                        end=(1.35, -1.20),
                        speed=0.60,
                        radius=0.22,
                        phase_offset_s=0.2,
                    ),
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
        ),
        DynamicScenario(
            name="diag_constvel_cross",
            description="双恒速斜向行人交叉切入航线",
            description_en="Two constant-velocity pedestrians intersecting diagonally",
            start=(-2.50, -0.40, 0.0),
            path=make_line_path((-2.50, -0.40), (2.70, 0.40)),
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_diag_1",
                        mode="constant_velocity",
                        start=(0.20, -1.90),
                        velocity=(-0.18, 0.56),
                        radius=0.22,
                        bounce=True,
                    ),
                    DynamicObstacle(
                        obs_id="ped_diag_2",
                        mode="constant_velocity",
                        start=(1.60, 1.85),
                        velocity=(-0.22, -0.52),
                        radius=0.22,
                        bounce=True,
                    ),
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
        ),
        DynamicScenario(
            name="turn_dynamic_ped",
            description="90° 急转弯叠加拐角往返行人干扰",
            description_en="90-degree sharp turn with oscillating corner pedestrian",
            start=(-0.60, 0.0, 0.0),
            path=l_turn_path,
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_corner_1",
                        mode="ping_pong",
                        start=(1.42, -0.35),
                        end=(1.42, 0.95),
                        speed=0.45,
                        radius=0.20,
                        dwell_s=0.2,
                    )
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
        ),
        DynamicScenario(
            name="crowd_weave_3ped",
            description="三行人混合模式（恒速 + 往返）穿梭避障",
            description_en="Three-pedestrian mixed crowd (constant-velocity + ping-pong)",
            start=(-2.70, 0.0, 0.0),
            path=make_line_path((-2.70, 0.0), (2.90, 0.0)),
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_cw_1",
                        mode="ping_pong",
                        start=(-1.00, -1.00),
                        end=(-1.00, 1.00),
                        speed=0.50,
                        radius=0.20,
                        phase_offset_s=0.4,
                    ),
                    DynamicObstacle(
                        obs_id="ped_cw_2",
                        mode="constant_velocity",
                        start=(1.05, 0.15),
                        velocity=(-0.34, 0.0),
                        radius=0.21,
                        bounce=True,
                    ),
                    DynamicObstacle(
                        obs_id="ped_cw_3",
                        mode="ping_pong",
                        start=(1.95, 1.10),
                        end=(1.95, -1.10),
                        speed=0.52,
                        radius=0.20,
                    ),
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
            max_steps=260,
        ),
        DynamicScenario(
            name="furniture_with_ped",
            description="静态家具客厅叠加走廊往返行人",
            description_en="Furnished living room with hallway ping-pong pedestrian",
            start=(-1.55, -1.20, math.pi / 2),
            path=furniture_path,
            env=DynamicObstacleEnv(
                static_obstacles=room_static,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_home_1",
                        mode="ping_pong",
                        start=(-0.60, 0.25),
                        end=(1.05, 0.25),
                        speed=0.42,
                        radius=0.20,
                        phase_offset_s=1.0,
                    )
                ],
            ),
            wall_boxes=walls,
            costmap_id="room_furniture",
            max_steps=260,
        ),
        DynamicScenario(
            name="s_curve_ped_overtake",
            description="S 形路径叠加同向低速与横穿双行人",
            description_en="S-curve path with slow co-directional and crossing pedestrians",
            start=(-2.60, -0.80, 0.0),
            path=s_curve_path,
            env=DynamicObstacleEnv(
                static_obstacles=walls,
                dynamic_obstacles=[
                    DynamicObstacle(
                        obs_id="ped_slow_1",
                        mode="constant_velocity",
                        start=(-1.45, -0.82),
                        velocity=(0.20, 0.0),
                        radius=0.20,
                        bounce=True,
                    ),
                    DynamicObstacle(
                        obs_id="ped_sc_cross",
                        mode="ping_pong",
                        start=(0.75, -0.35),
                        end=(0.75, 1.85),
                        speed=0.48,
                        radius=0.21,
                    ),
                ],
            ),
            wall_boxes=walls,
            costmap_id="walls_only",
            max_steps=260,
        ),
    ]
