"""纯 Python 手写 DWA（Dynamic Window Approach）局部规划控制器。

设计目标：
1. 零外部重依赖：仅使用 Python 标准库（math / dataclasses / typing），可直接离线运行
   或嵌入 ROS2 导航节点而无需额外安装第三方库。
2. 差速轮运动学约束：完整实现硬件速度上限与加减速度约束下的动态窗口计算、
   前向轨迹 Rollout 采样、三项标准评价函数（朝向/路径对齐代价、障碍物距离代价、
   速度收益代价）以及不可行场景下的安全急停兜底。
3. 接口对齐：与 src/nav_planner_node.py 中的 2D 占据栅格与膨胀代价图
   （RES=0.05、OX=OY=-4.0、W=H=160、R_LETHAL=3、R_SOFT=7）保持坐标与代价语义一致，
   并提供与 Pure Pursuit 风格一致的 compute_cmd(pose, vel, path, obstacles) 调用签名。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

# 与 src/nav_planner_node.py 保持一致的默认栅格与运动参数
DEFAULT_RES = 0.05
DEFAULT_ORIGIN_X = -4.0
DEFAULT_ORIGIN_Y = -4.0
DEFAULT_R_LETHAL = 3
DEFAULT_R_SOFT = 7


def _wrap_angle(angle: float) -> float:
    """将弧度角归一化到 [-pi, pi] 区间。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(value: float, low: float, high: float) -> float:
    """将数值钳位到 [low, high] 闭区间。"""
    if value < low:
        return low
    if value > high:
        return high
    return value


def _is_finite_pair(seq: Sequence[Any] | None) -> bool:
    """检查序列至少包含 2 个有限实数坐标。"""
    if seq is None or len(seq) < 2:
        return False
    try:
        x = float(seq[0])
        y = float(seq[1])
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and math.isfinite(y)


@dataclass(frozen=True)
class DWAConfig:
    """DWA 控制器配置参数（默认对齐差速轮扫地机仿真参数）。"""

    # 速度与角速度物理边界
    v_max: float = 0.70          # m/s，最大前进线速度
    v_min: float = 0.0           # m/s，最小线速度（默认禁止倒车）
    w_max: float = 1.10          # rad/s，最大角速度幅值

    # 加减速度动力学约束
    max_accel_v: float = 1.00    # m/s^2，最大线加速度
    max_decel_v: float = 1.50    # m/s^2，最大线减速度（制动能力）
    max_accel_w: float = 2.20    # rad/s^2，最大角加速度

    # 控制与前向采样参数
    dt: float = 0.10             # s，控制周期（用于计算单步动态窗口）
    sim_dt: float = 0.10         # s，前向轨迹积分步长
    predict_time: float = 1.50   # s，前向预测时长
    v_samples: int = 9           # 线速度采样档位数
    w_samples: int = 17          # 角速度采样档位数

    # 机器人几何与安全裕度（对齐 ros_nav_sim.py 中 BODY_R=0.17 m）
    robot_radius: float = 0.17   # m，机器人等效外接圆半径
    safety_margin: float = 0.06  # m，额外安全膨胀裕度

    # 路径跟踪与目标停靠参数（对齐 nav_planner_node.py 中 GOAL_TOL=0.28 m）
    lookahead_dist: float = 0.75 # m，局部跟踪前瞻距离
    goal_tolerance: float = 0.28 # m，到达目标的停靠半径
    slow_down_dist: float = 0.85 # m，进入减速停靠区的距离阈值
    approach_gain: float = 0.85  # 1/s，减速区内目标速度与剩余距离的比例系数

    # 三项标准评价函数权重（代价越小越优）
    heading_weight: float = 0.44    # 朝向/路径对齐代价权重
    clearance_weight: float = 0.36  # 障碍物距离代价权重
    velocity_weight: float = 0.20   # 速度收益代价权重
    max_clearance_ref: float = 1.00 # m，侧向最小净距代价饱和参考值
    free_space_horizon: float = 2.20  # m，沿候选圆弧向前探测无障通行距离上限（消除正对障碍死锁）
    heading_angle_ratio: float = 0.55  # 朝向代价中末态航向误差占比（其余为距离误差）

    # 占据代价图软代价惩罚权重（映射到 [0, 1] 障碍距离代价中）
    soft_cost_weight: float = 0.80


@dataclass(frozen=True)
class TrajectoryScore:
    """单条候选轨迹的三项标准评价代价及总代价（均为非负，越小越优）。"""

    heading_cost: float     # 朝向/路径对齐代价，[0, 1]
    clearance_cost: float   # 障碍物距离代价，[0, 1]
    velocity_cost: float    # 速度收益代价，[0, 1]
    total_cost: float       # 加权总代价
    min_clearance: float    # 轨迹全程最小障碍物表面净距（m）


@dataclass(frozen=True)
class InflationConfig:
    """代价地图指数衰减膨胀层配置（参数与代价语义严格对齐 Nav2 Inflation Layer）。

    代价值分段定义（以 lethal_cost=100、inscribed_cost=99 为例）：
    - 欧氏距离 d == 0：致死占据 lethal_cost（100.0）
    - 0 < d <= robot_radius：内切圆膨胀区 inscribed_cost（99.0，车体中心进入即必撞）
    - robot_radius < d <= inflation_radius：指数衰减软代价
      inscribed_cost * exp(-cost_scaling_factor * (d - robot_radius))
      （钳位至严格小于 inscribed_cost，避免与内切圆混淆）
    - d > inflation_radius：保持自由 0.0
    """

    robot_radius: float = 0.17         # m，机器人内切圆半径（Nav2 inscribed_radius）
    inflation_radius: float = 0.55     # m，最大膨胀半径（需 >= robot_radius）
    cost_scaling_factor: float = 5.0   # 1/m，指数衰减速率（越大衰减越快）
    inscribed_cost: float | None = None  # 可选：内切圆代价值；默认为 lethal_cost - 1.0
    inflate_unknown: bool = False      # 是否覆盖未知区域（原始值 < 0 的栅格）


def _validate_inflation_config(cfg: InflationConfig, lethal_cost: float) -> float:
    """校验膨胀层配置合法性并返回最终采用的内切圆代价值 inscribed_cost。"""
    nums = (cfg.robot_radius, cfg.inflation_radius, cfg.cost_scaling_factor)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in nums):
        raise ValueError("InflationConfig 数值参数必须为有限实数")
    if cfg.robot_radius < 0.0:
        raise ValueError("InflationConfig.robot_radius 不能为负数")
    if cfg.inflation_radius < 0.0 or cfg.inflation_radius < cfg.robot_radius:
        raise ValueError("InflationConfig.inflation_radius 必须大于等于 robot_radius")
    if cfg.cost_scaling_factor <= 0.0:
        raise ValueError("InflationConfig.cost_scaling_factor 必须大于 0")
    if lethal_cost <= 0.0 or not math.isfinite(lethal_cost):
        raise ValueError("Costmap2D.lethal_cost 必须为大于 0 的有限实数")

    if cfg.inscribed_cost is None:
        inscribed = lethal_cost - 1.0 if lethal_cost > 1.0 else lethal_cost * 0.99
    else:
        if isinstance(cfg.inscribed_cost, bool) or not math.isfinite(cfg.inscribed_cost):
            raise ValueError("InflationConfig.inscribed_cost 必须为有限实数")
        inscribed = float(cfg.inscribed_cost)
    if inscribed <= 0.0 or inscribed >= lethal_cost:
        raise ValueError("InflationConfig.inscribed_cost 必须严格位于 (0, lethal_cost) 区间内")
    return inscribed


def _compute_inflation_cost_value(
    dist_m: float,
    robot_radius: float,
    inflation_radius: float,
    cost_scaling_factor: float,
    lethal_cost: float,
    inscribed_cost: float,
) -> float:
    """按 Nav2 指数衰减公式计算距最近致死格 dist_m（m）处的膨胀代价。"""
    if dist_m <= 1e-12:
        return lethal_cost
    if dist_m <= robot_radius + 1e-12:
        return inscribed_cost
    if dist_m > inflation_radius + 1e-12:
        return 0.0
    decayed = inscribed_cost * math.exp(-cost_scaling_factor * (dist_m - robot_radius))
    # 确保严格低于内切圆代价值，避免浮点边界误判为内切碰撞区
    upper = max(0.0, inscribed_cost - 1e-6)
    return _clamp(decayed, 0.0, upper)


class Costmap2D:
    """2D 占据栅格与膨胀代价图轻量封装（兼容 numpy 数组或嵌套 list）。

    约定与 src/nav_planner_node.py 完全一致：
    - 索引顺序为 data[j][i]（行 j 对应 Y 轴，列 i 对应 X 轴）
    - 世界坐标到栅格索引使用 math.floor((coord - origin) / resolution)
    - 代价语义：>= lethal_cost 视为致死占据；[inscribed_cost, lethal_cost) 为内切圆碰撞区；
      (0, inscribed_cost) 为指数衰减膨胀软代价；0 为自由；< 0 为未知区域。
    """

    def __init__(
        self,
        data: Sequence[Sequence[float]],
        origin_x: float = DEFAULT_ORIGIN_X,
        origin_y: float = DEFAULT_ORIGIN_Y,
        resolution: float = DEFAULT_RES,
        lethal_cost: float = 100.0,
        soft_cost_scale: float = 100.0,
        unknown_cost: float = 15.0,
        *,
        inscribed_cost: float | None = None,
        inflation_config: InflationConfig | None = None,
        distance_grid: list[list[float]] | None = None,
    ) -> None:
        if (
            not math.isfinite(resolution)
            or resolution <= 0.0
            or not math.isfinite(origin_x)
            or not math.isfinite(origin_y)
            or not math.isfinite(lethal_cost)
            or not math.isfinite(soft_cost_scale)
            or not math.isfinite(unknown_cost)
        ):
            raise ValueError("Costmap2D 坐标原点、分辨率与代价阈值必须为合法有限数值")
        self.data = data
        self.height = len(data)
        self.width = max((len(row) for row in data), default=0) if self.height > 0 else 0
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.resolution = float(resolution)
        self.lethal_cost = float(lethal_cost)
        self.soft_cost_scale = max(1.0, float(soft_cost_scale))
        self.unknown_cost = float(unknown_cost)
        if inscribed_cost is not None:
            if isinstance(inscribed_cost, bool) or not math.isfinite(inscribed_cost):
                raise ValueError("Costmap2D.inscribed_cost 必须为有限实数")
            self.inscribed_cost = float(inscribed_cost)
        else:
            self.inscribed_cost = self.lethal_cost - 1.0 if self.lethal_cost > 1.0 else self.lethal_cost * 0.99
        self.inflation_config = inflation_config
        self._distance_grid = distance_grid

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        """将世界坐标 (x, y) 转为栅格索引 (i, j)，越界或非法值返回 None。"""
        try:
            xf = float(x)
            yf = float(y)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(xf) and math.isfinite(yf)):
            return None
        i = math.floor((xf - self.origin_x) / self.resolution)
        j = math.floor((yf - self.origin_y) / self.resolution)
        if 0 <= i < self.width and 0 <= j < self.height:
            return i, j
        return None

    def cell_to_world(self, i: int, j: int) -> tuple[float, float]:
        """将栅格索引 (i, j) 转为单元中心世界坐标 (x, y)。"""
        return (
            self.origin_x + (i + 0.5) * self.resolution,
            self.origin_y + (j + 0.5) * self.resolution,
        )

    def get_cost(self, x: float, y: float) -> float:
        """查询世界坐标 (x, y) 处的栅格代价值；越界或异常单元格视为致死代价。"""
        cell = self.world_to_cell(x, y)
        if cell is None:
            return self.lethal_cost
        i, j = cell
        try:
            row = self.data[j]
            if i >= len(row):
                return self.lethal_cost
            raw = float(row[i])
        except (IndexError, TypeError, ValueError):
            return self.lethal_cost
        if not math.isfinite(raw):
            return self.lethal_cost
        if raw < 0.0:
            # 未知区域给予温和惩罚，避免把未知空地误判为必撞墙
            return self.unknown_cost
        return raw

    def is_lethal(self, x: float, y: float) -> bool:
        """判断世界坐标 (x, y) 是否落入致死障碍或地图边界外。"""
        return self.get_cost(x, y) >= self.lethal_cost

    def is_inscribed(self, x: float, y: float) -> bool:
        """判断世界坐标 (x, y) 是否落入致死障碍、内切圆碰撞区或地图边界外。"""
        return self.get_cost(x, y) >= self.inscribed_cost

    def distance_to_lethal(self, x: float, y: float) -> float:
        """查询世界坐标 (x, y) 到最近致死格的欧氏距离（m）。

        经 apply_inflation 生成的代价图会返回精确欧氏距离（超出膨胀半径返回 inf，
        越界或致死格返回 0.0）；未膨胀地图则退化为致死返回 0.0、非致死返回 inf。
        """
        cell = self.world_to_cell(x, y)
        if cell is None:
            return 0.0
        i, j = cell
        if self._distance_grid is not None:
            if 0 <= j < len(self._distance_grid) and 0 <= i < len(self._distance_grid[j]):
                return self._distance_grid[j][i]
            return 0.0
        return 0.0 if self.is_lethal(x, y) else math.inf

    def get_inflation_info(self) -> dict[str, Any]:
        """返回当前代价图膨胀层配置摘要，便于日志与调试核对。"""
        cfg = self.inflation_config
        return {
            "inflated": cfg is not None,
            "robot_radius": cfg.robot_radius if cfg is not None else None,
            "inflation_radius": cfg.inflation_radius if cfg is not None else None,
            "cost_scaling_factor": cfg.cost_scaling_factor if cfg is not None else None,
            "inscribed_cost": self.inscribed_cost,
            "lethal_cost": self.lethal_cost,
            "resolution": self.resolution,
        }

    def apply_inflation(
        self,
        config: InflationConfig | None = None,
        *,
        robot_radius: float | None = None,
        inflation_radius: float | None = None,
        cost_scaling_factor: float | None = None,
        inscribed_cost: float | None = None,
        inflate_unknown: bool | None = None,
    ) -> "Costmap2D":
        """返回叠加了标准指数衰减膨胀层的新 Costmap2D 实例（不修改原图数据）。

        实现方式：类比“以墙壁边缘为圆心往外刷渐变警戒圈”。
        先筛出所有边界致死格（跳过 4 邻域全为致死的实心内部格，数学上对非致死格
        欧氏最近距离完全等价），再用预计算的圆形相对偏移掩膜计算各栅格到最近致死格
        的欧氏距离，最后按 Nav2 指数衰减公式映射到 [0, lethal_cost]。
        """
        base = config if config is not None else InflationConfig()
        eff_cfg = InflationConfig(
            robot_radius=base.robot_radius if robot_radius is None else robot_radius,
            inflation_radius=base.inflation_radius if inflation_radius is None else inflation_radius,
            cost_scaling_factor=(
                base.cost_scaling_factor if cost_scaling_factor is None else cost_scaling_factor
            ),
            inscribed_cost=base.inscribed_cost if inscribed_cost is None else inscribed_cost,
            inflate_unknown=base.inflate_unknown if inflate_unknown is None else inflate_unknown,
        )
        eff_inscribed = _validate_inflation_config(eff_cfg, self.lethal_cost)

        h = self.height
        w = self.width
        if h == 0 or w == 0:
            return Costmap2D(
                [],
                origin_x=self.origin_x,
                origin_y=self.origin_y,
                resolution=self.resolution,
                lethal_cost=self.lethal_cost,
                soft_cost_scale=self.soft_cost_scale,
                unknown_cost=self.unknown_cost,
                inscribed_cost=eff_inscribed,
                inflation_config=eff_cfg,
                distance_grid=[],
            )

        # 规整输入栅格：处理锯齿行、NaN/非法值（与 get_cost 语义一致，视为致死）与未知格(<0)
        base_grid: list[list[float]] = []
        lethal_mask: list[list[bool]] = []
        for j in range(h):
            src_row = self.data[j]
            row_len = len(src_row)
            val_row: list[float] = []
            l_row: list[bool] = []
            for i in range(w):
                if i >= row_len:
                    raw = self.lethal_cost
                else:
                    try:
                        raw = float(src_row[i])
                    except (TypeError, ValueError):
                        raw = self.lethal_cost
                    if not math.isfinite(raw):
                        raw = self.lethal_cost
                val_row.append(raw)
                l_row.append(raw >= self.lethal_cost)
            base_grid.append(val_row)
            lethal_mask.append(l_row)

        # 预计算圆形膨胀掩膜：(di, dj, dist_m, cost_val)
        r_cells = int(math.ceil(eff_cfg.inflation_radius / self.resolution))
        r_m = eff_cfg.inflation_radius
        offsets: list[tuple[int, int, float, float]] = []
        for dj in range(-r_cells, r_cells + 1):
            for di in range(-r_cells, r_cells + 1):
                if di == 0 and dj == 0:
                    continue
                dist_m = math.hypot(di, dj) * self.resolution
                if dist_m <= r_m + 1e-12:
                    c_val = _compute_inflation_cost_value(
                        dist_m,
                        eff_cfg.robot_radius,
                        eff_cfg.inflation_radius,
                        eff_cfg.cost_scaling_factor,
                        self.lethal_cost,
                        eff_inscribed,
                    )
                    if c_val > 0.0:
                        offsets.append((di, dj, dist_m, c_val))

        # 收集边界致死格种子（4 邻域全致死的实心内部格无需重复广播）
        dist_grid = [[0.0 if lethal_mask[j][i] else math.inf for i in range(w)] for j in range(h)]
        out_grid = [row[:] for row in base_grid]
        for j in range(h):
            l_row = lethal_mask[j]
            for i in range(w):
                if not l_row[i]:
                    continue
                if (
                    0 < i < w - 1
                    and 0 < j < h - 1
                    and l_row[i - 1]
                    and l_row[i + 1]
                    and lethal_mask[j - 1][i]
                    and lethal_mask[j + 1][i]
                ):
                    continue
                for di, dj, dist_m, c_val in offsets:
                    ni = i + di
                    nj = j + dj
                    if 0 <= ni < w and 0 <= nj < h:
                        if lethal_mask[nj][ni]:
                            continue
                        orig_val = base_grid[nj][ni]
                        if orig_val < 0.0 and not eff_cfg.inflate_unknown:
                            continue
                        if dist_m < dist_grid[nj][ni]:
                            dist_grid[nj][ni] = dist_m
                        if c_val > out_grid[nj][ni]:
                            out_grid[nj][ni] = c_val

        return Costmap2D(
            out_grid,
            origin_x=self.origin_x,
            origin_y=self.origin_y,
            resolution=self.resolution,
            lethal_cost=self.lethal_cost,
            soft_cost_scale=self.soft_cost_scale,
            unknown_cost=self.unknown_cost,
            inscribed_cost=eff_inscribed,
            inflation_config=eff_cfg,
            distance_grid=dist_grid,
        )

    @classmethod
    def from_obstacles(
        cls,
        obstacles: Any,
        *,
        width: int = 160,
        height: int = 160,
        origin_x: float = DEFAULT_ORIGIN_X,
        origin_y: float = DEFAULT_ORIGIN_Y,
        resolution: float = DEFAULT_RES,
        lethal_cost: float = 100.0,
        soft_cost_scale: float = 100.0,
        unknown_cost: float = 15.0,
        inflation: InflationConfig | None = None,
    ) -> "Costmap2D":
        """从几何障碍列表（点 / 圆 / AABB 盒）光栅化构建占据栅格，可选直接叠加膨胀层。"""
        if isinstance(width, bool) or isinstance(height, bool) or width < 0 or height < 0:
            raise ValueError("Costmap2D.from_obstacles 的宽高必须为非负整数")
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("Costmap2D.from_obstacles 的分辨率必须大于 0")
        grid = [[0.0 for _ in range(int(width))] for _ in range(int(height))]
        points, circles, boxes = _parse_obstacles(obstacles)
        w = int(width)
        h = int(height)
        half_res = resolution * 0.5

        # 点障碍直接占据所在栅格
        for ox, oy in points:
            i = math.floor((ox - origin_x) / resolution)
            j = math.floor((oy - origin_y) / resolution)
            if 0 <= i < w and 0 <= j < h:
                grid[j][i] = lethal_cost

        # 圆障碍按包围盒局部遍历光栅化
        for ox, oy, rad in circles:
            i_min = max(0, math.floor((ox - rad - origin_x) / resolution))
            i_max = min(w - 1, math.floor((ox + rad - origin_x) / resolution))
            j_min = max(0, math.floor((oy - rad - origin_y) / resolution))
            j_max = min(h - 1, math.floor((oy + rad - origin_y) / resolution))
            r_eff = rad + half_res * 0.5
            r_eff2 = r_eff * r_eff
            for j in range(j_min, j_max + 1):
                wy = origin_y + (j + 0.5) * resolution
                dy = wy - oy
                for i in range(i_min, i_max + 1):
                    wx = origin_x + (i + 0.5) * resolution
                    dx = wx - ox
                    if dx * dx + dy * dy <= r_eff2:
                        grid[j][i] = lethal_cost

        # AABB 盒障碍按包围盒范围直接标记致死
        for x0, x1, y0, y1 in boxes:
            i_min = max(0, math.floor((x0 - origin_x) / resolution))
            i_max = min(w - 1, math.floor((x1 - origin_x) / resolution))
            j_min = max(0, math.floor((y0 - origin_y) / resolution))
            j_max = min(h - 1, math.floor((y1 - origin_y) / resolution))
            for j in range(j_min, j_max + 1):
                for i in range(i_min, i_max + 1):
                    grid[j][i] = lethal_cost

        base_cm = cls(
            grid,
            origin_x=origin_x,
            origin_y=origin_y,
            resolution=resolution,
            lethal_cost=lethal_cost,
            soft_cost_scale=soft_cost_scale,
            unknown_cost=unknown_cost,
        )
        if inflation is not None:
            return base_cm.apply_inflation(inflation)
        return base_cm

    def extract_obstacles(
        self,
        x: float,
        y: float,
        max_range: float = 1.6,
        lethal_threshold: float | None = None,
    ) -> list[tuple[float, float]]:
        """提取机器人周围局部窗口内的致死栅格中心点，便于与几何障碍接口共用。"""
        try:
            xf, yf, rf = float(x), float(y), float(max_range)
        except (TypeError, ValueError):
            return []
        if not (math.isfinite(xf) and math.isfinite(yf) and math.isfinite(rf)) or rf <= 0.0:
            return []
        if self.height == 0 or self.width == 0:
            return []
        threshold = self.lethal_cost if lethal_threshold is None else float(lethal_threshold)
        r_cells = max(1, int(math.ceil(rf / self.resolution)))
        cx = math.floor((xf - self.origin_x) / self.resolution)
        cy = math.floor((yf - self.origin_y) / self.resolution)
        i_min = max(0, cx - r_cells)
        i_max = min(self.width - 1, cx + r_cells)
        j_min = max(0, cy - r_cells)
        j_max = min(self.height - 1, cy + r_cells)
        max_r2 = rf * rf

        pts: list[tuple[float, float]] = []
        for j in range(j_min, j_max + 1):
            row = self.data[j]
            row_len = len(row)
            wy = self.origin_y + (j + 0.5) * self.resolution
            dy = wy - yf
            for i in range(i_min, min(i_max + 1, row_len)):
                try:
                    raw = float(row[i])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(raw) or raw < threshold:
                    continue
                wx = self.origin_x + (i + 0.5) * self.resolution
                dx = wx - xf
                if dx * dx + dy * dy <= max_r2:
                    pts.append((wx, wy))
        return pts


def _validate_config(cfg: DWAConfig) -> None:
    """校验 DWAConfig 全部关键参数范围与有限性，拒绝明显非法配置。"""
    numeric_fields = (
        cfg.v_max, cfg.v_min, cfg.w_max,
        cfg.max_accel_v, cfg.max_decel_v, cfg.max_accel_w,
        cfg.dt, cfg.sim_dt, cfg.predict_time,
        cfg.robot_radius, cfg.safety_margin,
        cfg.lookahead_dist, cfg.goal_tolerance, cfg.slow_down_dist, cfg.approach_gain,
        cfg.heading_weight, cfg.clearance_weight, cfg.velocity_weight,
        cfg.max_clearance_ref, cfg.free_space_horizon, cfg.heading_angle_ratio,
        cfg.soft_cost_weight,
    )
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in numeric_fields):
        raise ValueError("DWAConfig 数值参数必须为有限实数")
    if cfg.v_max <= 0.0:
        raise ValueError("DWAConfig.v_max 必须大于 0")
    if cfg.v_min > cfg.v_max:
        raise ValueError("DWAConfig.v_min 不能大于 v_max")
    if cfg.w_max <= 0.0:
        raise ValueError("DWAConfig.w_max 必须大于 0")
    if cfg.max_accel_v <= 0.0 or cfg.max_decel_v <= 0.0 or cfg.max_accel_w <= 0.0:
        raise ValueError("DWAConfig 加减速度上限必须全部大于 0")
    if cfg.dt <= 0.0 or cfg.sim_dt <= 0.0 or cfg.predict_time <= 0.0:
        raise ValueError("DWAConfig 时间步长与预测时长必须全部大于 0")
    if isinstance(cfg.v_samples, bool) or isinstance(cfg.w_samples, bool) or cfg.v_samples < 1 or cfg.w_samples < 1:
        raise ValueError("DWAConfig 速度与角速度采样档位数至少为 1")
    if cfg.robot_radius < 0.0 or cfg.safety_margin < 0.0 or cfg.goal_tolerance < 0.0:
        raise ValueError("DWAConfig 半径、安全裕度与目标容差不能为负数")
    if cfg.heading_weight < 0.0 or cfg.clearance_weight < 0.0 or cfg.velocity_weight < 0.0:
        raise ValueError("DWAConfig 三项评价权重不能为负数")
    if (cfg.heading_weight + cfg.clearance_weight + cfg.velocity_weight) <= 0.0:
        raise ValueError("DWAConfig 三项评价权重之和必须大于 0")
    if cfg.max_clearance_ref <= 0.0 or cfg.free_space_horizon <= 0.0:
        raise ValueError("DWAConfig 距离参考上限与前向探测弧长必须大于 0")


def _parse_obstacles(
    obstacles: Any,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """清洗障碍物输入，按点 (x,y)、圆 (x,y,r) 和 AABB 盒 (xmin,xmax,ymin,ymax) 分类。"""
    points: list[tuple[float, float]] = []
    circles: list[tuple[float, float, float]] = []
    boxes: list[tuple[float, float, float, float]] = []
    if obstacles is None or isinstance(obstacles, (str, bytes)):
        return points, circles, boxes

    try:
        iterator = iter(obstacles)
    except TypeError:
        return points, circles, boxes

    for item in iterator:
        if isinstance(item, (str, bytes)):
            continue
        try:
            n = len(item)
        except TypeError:
            continue
        try:
            if n == 2:
                ox, oy = float(item[0]), float(item[1])
                if math.isfinite(ox) and math.isfinite(oy):
                    points.append((ox, oy))
            elif n == 3:
                ox, oy, rad = float(item[0]), float(item[1]), float(item[2])
                if math.isfinite(ox) and math.isfinite(oy) and math.isfinite(rad):
                    circles.append((ox, oy, max(0.0, rad)))
            elif n == 4:
                x0, x1, y0, y1 = (
                    float(item[0]),
                    float(item[1]),
                    float(item[2]),
                    float(item[3]),
                )
                if all(math.isfinite(v) for v in (x0, x1, y0, y1)):
                    boxes.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
        except (TypeError, ValueError):
            continue

    return points, circles, boxes


def _point_to_aabb_dist(
    px: float,
    py: float,
    box: tuple[float, float, float, float],
) -> float:
    """计算二维点到轴对齐包围盒 (xmin, xmax, ymin, ymax) 的欧氏距离。"""
    x0, x1, y0, y1 = box
    dx = 0.0
    if px < x0:
        dx = x0 - px
    elif px > x1:
        dx = px - x1
    dy = 0.0
    if py < y0:
        dy = y0 - py
    elif py > y1:
        dy = py - y1
    return math.hypot(dx, dy)


def _min_surface_clearance(
    px: float,
    py: float,
    robot_radius: float,
    points: list[tuple[float, float]],
    circles: list[tuple[float, float, float]],
    boxes: list[tuple[float, float, float, float]],
) -> float:
    """计算机器人圆盘表面在 (px, py) 处到所有几何障碍物的最小净距。"""
    best = math.inf
    for ox, oy in points:
        d = math.hypot(px - ox, py - oy) - robot_radius
        if d < best:
            best = d
    for ox, oy, rad in circles:
        d = math.hypot(px - ox, py - oy) - rad - robot_radius
        if d < best:
            best = d
    for box in boxes:
        d = _point_to_aabb_dist(px, py, box) - robot_radius
        if d < best:
            best = d
    return best


def _linspace(low: float, high: float, count: int) -> list[float]:
    """在 [low, high] 上生成均匀采样序列（无 numpy 依赖）。"""
    n = max(1, int(count))
    if n == 1 or math.isclose(low, high, abs_tol=1e-12):
        return [(low + high) * 0.5]
    step = (high - low) / (n - 1)
    return [low + k * step for k in range(n)]


class DWALocalPlanner:
    """差速轮 DWA 局部路径规划器。

    使用方式与 Pure Pursuit 类似：
        planner = DWALocalPlanner()
        v, w = planner.compute_cmd(pose=(x, y, yaw), vel=(v_cur, w_cur),
                                   path=waypoints, obstacles=obs_list)
    """

    def __init__(self, config: DWAConfig | None = None) -> None:
        cfg = config if config is not None else DWAConfig()
        _validate_config(cfg)
        self.cfg = cfg
        # 供调试、日志与单元测试检查的最近一次规划状态
        self.last_status: str = "IDLE"
        self.last_window: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.last_trajectory: list[tuple[float, float, float]] = []
        self.last_score: TrajectoryScore | None = None
        self.last_min_clearance: float = math.inf
        self.last_candidates_count: int = 0
        self.last_feasible_count: int = 0
        # 记录上一次主动避障转向符号，用于对称障碍前打破左右平局防止抖动
        self._last_turn_sign: float = 1.0

    def compute_dynamic_window(
        self,
        v: float,
        w: float,
    ) -> tuple[float, float, float, float]:
        """计算当前速度 (v, w) 下融合硬件边界与加减速度约束的动态窗口。

        返回 (v_lo, v_hi, w_lo, w_hi)，并保证 v_min <= v_lo <= v_hi <= v_max
        以及 -w_max <= w_lo <= w_hi <= w_max。
        """
        cfg = self.cfg
        vc = _clamp(float(v), cfg.v_min, cfg.v_max)
        wc = _clamp(float(w), -cfg.w_max, cfg.w_max)

        # 类似“刹车和油门一次最多能调多大”：在物理极值与单步加减速窗口间取交集
        v_lo = max(cfg.v_min, vc - cfg.max_decel_v * cfg.dt)
        v_hi = min(cfg.v_max, vc + cfg.max_accel_v * cfg.dt)
        w_lo = max(-cfg.w_max, wc - cfg.max_accel_w * cfg.dt)
        w_hi = min(cfg.w_max, wc + cfg.max_accel_w * cfg.dt)

        v_lo = _clamp(v_lo, cfg.v_min, cfg.v_max)
        v_hi = _clamp(v_hi, v_lo, cfg.v_max)
        w_lo = _clamp(w_lo, -cfg.w_max, cfg.w_max)
        w_hi = _clamp(w_hi, w_lo, cfg.w_max)
        return (v_lo, v_hi, w_lo, w_hi)

    def rollout_trajectory(
        self,
        pose: tuple[float, float, float],
        v: float,
        w: float,
        predict_time: float | None = None,
    ) -> list[tuple[float, float, float]]:
        """按差速轮圆弧运动学模型对恒定指令 (v, w) 做前向轨迹 Rollout。"""
        cfg = self.cfg
        horizon = cfg.predict_time if predict_time is None else max(cfg.sim_dt, float(predict_time))
        sim_dt = max(1e-3, cfg.sim_dt)
        steps = max(1, int(round(horizon / sim_dt)))

        x, y, yaw = pose
        traj: list[tuple[float, float, float]] = [(x, y, yaw)]
        for _ in range(steps):
            if abs(w) < 1e-6:
                x += v * math.cos(yaw) * sim_dt
                y += v * math.sin(yaw) * sim_dt
            else:
                d_yaw = w * sim_dt
                r = v / w
                next_yaw = yaw + d_yaw
                x += r * (math.sin(next_yaw) - math.sin(yaw))
                y += r * (math.cos(yaw) - math.cos(next_yaw))
                yaw = _wrap_angle(next_yaw)
            traj.append((x, y, yaw))
        return traj

    def _select_lookahead_target(
        self,
        x: float,
        y: float,
        path: list[tuple[float, float]],
        points: list[tuple[float, float]],
        circles: list[tuple[float, float, float]],
        boxes: list[tuple[float, float, float, float]],
        costmap: Costmap2D | None,
    ) -> tuple[float, float]:
        """从全局路径上选取局部前瞻点；若候选点被障碍占据则自动前移到安全路点。"""
        cfg = self.cfg
        nearest_idx = min(
            range(len(path)),
            key=lambda k: (path[k][0] - x) ** 2 + (path[k][1] - y) ** 2,
        )
        chosen_idx = len(path) - 1
        for k in range(nearest_idx, len(path)):
            if math.hypot(path[k][0] - x, path[k][1] - y) >= cfg.lookahead_dist:
                chosen_idx = k
                break

        # 若前瞻点正好压在障碍物内，尽量沿路径向前跳过被挡段
        for k in range(chosen_idx, len(path)):
            tx, ty = path[k]
            clr = _min_surface_clearance(tx, ty, cfg.robot_radius, points, circles, boxes)
            blocked_by_map = costmap is not None and costmap.is_lethal(tx, ty)
            if clr > cfg.safety_margin and not blocked_by_map:
                return tx, ty
        return path[chosen_idx]

    def _evaluate_trajectory_safety(
        self,
        traj: list[tuple[float, float, float]],
        v: float,
        points: list[tuple[float, float]],
        circles: list[tuple[float, float, float]],
        boxes: list[tuple[float, float, float, float]],
        costmap: Costmap2D | None,
    ) -> tuple[bool, float, float]:
        """检查轨迹是否满足无碰撞与制动可停条件，返回 (feasible, min_clearance, max_soft_norm)。"""
        cfg = self.cfg
        min_clr = math.inf
        max_soft_norm = 0.0
        has_geo = bool(points or circles or boxes)
        check_points = traj[1:] if len(traj) > 1 else traj
        # 制动距离安全检查：当前车速急刹至少需要的净距，避免高车速冲进障碍
        braking_dist = (v * v) / max(2.0 * cfg.max_decel_v, 1e-6) if v > 0.0 else 0.0

        for px, py, _ in check_points:
            if has_geo:
                clr = _min_surface_clearance(px, py, cfg.robot_radius, points, circles, boxes)
                if clr < min_clr:
                    min_clr = clr
                if clr <= cfg.safety_margin:
                    return False, clr, 1.0
            if costmap is not None:
                c = costmap.get_cost(px, py)
                if c >= costmap.lethal_cost:
                    return False, min(min_clr, 0.0), 1.0
                if c > 0.0:
                    norm_c = _clamp(c / costmap.soft_cost_scale, 0.0, 1.0)
                    if norm_c > max_soft_norm:
                        max_soft_norm = norm_c

        # 若前向轨迹尽头的速度仍需额外制动距离，再检查额外刹车裕度
        if has_geo and v > 1e-3 and braking_dist > 0.0:
            ex, ey, eyaw = traj[-1]
            # 沿末态航向多探一个制动距离，防止接近预测视野边缘时来不及刹车
            bx = ex + braking_dist * math.cos(eyaw)
            by = ey + braking_dist * math.sin(eyaw)
            end_clr = _min_surface_clearance(bx, by, cfg.robot_radius, points, circles, boxes)
            if end_clr <= cfg.safety_margin:
                return False, min(min_clr, end_clr), 1.0

        return True, min_clr, max_soft_norm

    def _probe_arc_free_distance(
        self,
        pose: tuple[float, float, float],
        v: float,
        w: float,
        points: list[tuple[float, float]],
        circles: list[tuple[float, float, float]],
        boxes: list[tuple[float, float, float, float]],
        costmap: Costmap2D | None,
    ) -> float:
        """沿候选圆弧向前探测无碰撞可通行弧长（经典 DWA dist(v, w)）。

        仅做轻量前向采样：当障碍物正对车头时，即使当前步角速度很小，
        微微偏向左右两侧的圆弧也比直行更晚触碰障碍，从而立即启动转向绕障，
        避免在障碍物正前方因局部极小值而直行停死。
        """
        cfg = self.cfg
        has_geo = bool(points or circles or boxes)
        if not has_geo and costmap is None:
            return cfg.free_space_horizon

        # 当线速度接近 0 时，用基准探索速度沿候选角速度方向探查前方开阔度
        probe_v = max(v, min(cfg.v_max, 0.35))
        step_s = 0.14
        step_dt = step_s / max(probe_v, 1e-6)
        steps = max(1, int(math.ceil(cfg.free_space_horizon / step_s)))
        x, y, yaw = pose
        travelled = 0.0

        for _ in range(steps):
            if abs(w) < 1e-6:
                x += probe_v * math.cos(yaw) * step_dt
                y += probe_v * math.sin(yaw) * step_dt
            else:
                # 稍微放大原地转向角速度的探查等效曲率，体现后续多拍可继续加角速度的能力
                eff_w = w if v > 0.05 else _clamp(w * 2.0, -cfg.w_max, cfg.w_max)
                next_yaw = yaw + eff_w * step_dt
                r = probe_v / eff_w
                x += r * (math.sin(next_yaw) - math.sin(yaw))
                y += r * (math.cos(yaw) - math.cos(next_yaw))
                yaw = next_yaw
            travelled += step_s

            if has_geo:
                clr = _min_surface_clearance(x, y, cfg.robot_radius, points, circles, boxes)
                if clr <= cfg.safety_margin:
                    return travelled
            if costmap is not None and costmap.is_lethal(x, y):
                return travelled

        return cfg.free_space_horizon

    def score_trajectory(
        self,
        traj: list[tuple[float, float, float]],
        v: float,
        target: tuple[float, float],
        start_dist_to_target: float,
        v_ref: float,
        min_clearance: float,
        max_soft_norm: float = 0.0,
        arc_free_dist: float | None = None,
    ) -> TrajectoryScore:
        """计算单条可行轨迹的三项标准评价代价（朝向/路径对齐、障碍距离、速度收益）。"""
        cfg = self.cfg
        ex, ey, eyaw = traj[-1]
        tx, ty = target

        # 1) 朝向/路径对齐代价：末态航向偏角 + 距前瞻目标的归一化剩余距离
        target_angle = math.atan2(ty - ey, tx - ex)
        angle_err = abs(_wrap_angle(target_angle - eyaw)) / math.pi
        end_dist = math.hypot(tx - ex, ty - ey)
        dist_scale = max(start_dist_to_target, cfg.lookahead_dist, 0.5)
        dist_err = _clamp(end_dist / (dist_scale + cfg.v_max * cfg.predict_time), 0.0, 1.0)
        alpha = _clamp(cfg.heading_angle_ratio, 0.0, 1.0)
        heading_cost = alpha * angle_err + (1.0 - alpha) * dist_err

        # 2) 障碍物距离代价：综合轨迹侧向最小净距、膨胀软代价与前向圆弧可通行弧长
        if math.isfinite(min_clearance):
            clr_ref = max(cfg.max_clearance_ref, cfg.safety_margin + 0.1)
            geo_cost = 1.0 - _clamp(min_clearance / clr_ref, 0.0, 1.0)
        else:
            geo_cost = 0.0
        soft_cost = _clamp(max_soft_norm * cfg.soft_cost_weight, 0.0, 1.0)
        arc_cost = 0.0
        if arc_free_dist is not None and cfg.free_space_horizon > 1e-6:
            arc_cost = 1.0 - _clamp(arc_free_dist / cfg.free_space_horizon, 0.0, 1.0)
        clearance_cost = max(soft_cost, 0.45 * geo_cost + 0.55 * arc_cost)

        # 3) 速度收益代价：巡航时 v_ref=v_max，速度越快代价越低；
        #    靠近目标或需原地转向时 v_ref 下调，自动引导减速或原地旋转。
        v_denom = max(cfg.v_max, 1e-6)
        velocity_cost = _clamp(abs(v_ref - v) / v_denom, 0.0, 1.0)

        total_cost = (
            cfg.heading_weight * heading_cost
            + cfg.clearance_weight * clearance_cost
            + cfg.velocity_weight * velocity_cost
        )
        return TrajectoryScore(
            heading_cost=heading_cost,
            clearance_cost=clearance_cost,
            velocity_cost=velocity_cost,
            total_cost=total_cost,
            min_clearance=min_clearance,
        )

    def _emergency_stop(self, status: str) -> tuple[float, float]:
        """安全急停兜底：输出零速度并记录状态。"""
        self.last_status = status
        self.last_trajectory = []
        self.last_score = None
        self.last_min_clearance = math.inf
        return (0.0, 0.0)

    def compute_cmd(
        self,
        pose: Sequence[float] | None,
        vel: Sequence[float] | None,
        path: Sequence[Sequence[float]] | None,
        obstacles: Any = None,
        *,
        costmap: Costmap2D | None = None,
        dist_goal: float | None = None,
    ) -> tuple[float, float]:
        """计算当前控制周期的最佳差速轮速度指令 (v, w)。

        参数与 Pure Pursuit 调用方式对齐：
        - pose: (x, y, yaw) 当前位姿（m, m, rad）
        - vel: (v, w) 当前实际线速度与角速度（m/s, rad/s）
        - path: [(x0, y0), ...] 参考路径点序列
        - obstacles: 可选，支持点集 [(x,y)]、圆集 [(x,y,r)]、AABB 盒集 [(x0,x1,y0,y1)]、
          或直接传入 Costmap2D 实例
        - costmap: 可选，额外传入的 2D 膨胀代价图 Costmap2D
        - dist_goal: 可选，到最终目标点的真实剩余距离；省略时由 path[-1] 计算
        """
        cfg = self.cfg
        self.last_candidates_count = 0
        self.last_feasible_count = 0

        # ---- 1. 输入校验与极端异常兜底 ----
        if pose is None or isinstance(pose, (str, bytes)):
            return self._emergency_stop("INVALID_INPUT")
        try:
            if len(pose) < 3:
                return self._emergency_stop("INVALID_INPUT")
            x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        except (TypeError, ValueError, IndexError):
            return self._emergency_stop("INVALID_INPUT")
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            return self._emergency_stop("INVALID_INPUT")

        if vel is None or isinstance(vel, (str, bytes)):
            return self._emergency_stop("INVALID_INPUT")
        try:
            if len(vel) < 2:
                return self._emergency_stop("INVALID_INPUT")
            v_cur, w_cur = float(vel[0]), float(vel[1])
        except (TypeError, ValueError, IndexError):
            return self._emergency_stop("INVALID_INPUT")
        if not (math.isfinite(v_cur) and math.isfinite(w_cur)):
            return self._emergency_stop("INVALID_INPUT")

        if path is None or isinstance(path, (str, bytes)):
            return self._emergency_stop("EMPTY_PATH")
        try:
            path_iter = iter(path)
        except TypeError:
            return self._emergency_stop("INVALID_INPUT")
        clean_path: list[tuple[float, float]] = []
        for pt in path_iter:
            if isinstance(pt, (str, bytes)):
                continue
            try:
                if _is_finite_pair(pt):
                    clean_path.append((float(pt[0]), float(pt[1])))
            except TypeError:
                continue
        if not clean_path:
            return self._emergency_stop("EMPTY_PATH")

        # 兼容将 Costmap2D 直接传入 obstacles 槽位或单独经 costmap 传入
        active_costmap = costmap
        geo_obs = obstacles
        if isinstance(obstacles, Costmap2D):
            active_costmap = obstacles
            geo_obs = None
        points, circles, boxes = _parse_obstacles(geo_obs)

        # ---- 2. 目标到达判断与减速停靠参考速度 ----
        goal_x, goal_y = clean_path[-1]
        true_dist_goal: float | None = None
        if dist_goal is not None:
            try:
                dg = float(dist_goal)
                if math.isfinite(dg):
                    true_dist_goal = max(0.0, dg)
            except (TypeError, ValueError):
                true_dist_goal = None
        if true_dist_goal is None:
            true_dist_goal = math.hypot(goal_x - x, goal_y - y)

        if true_dist_goal <= cfg.goal_tolerance:
            return self._emergency_stop("GOAL_REACHED")

        # ---- 3. 动态窗口与采样网格 ----
        v_lo, v_hi, w_lo, w_hi = self.compute_dynamic_window(v_cur, w_cur)
        self.last_window = (v_lo, v_hi, w_lo, w_hi)
        target = self._select_lookahead_target(
            x, y, clean_path, points, circles, boxes, active_costmap
        )
        start_dist_to_target = math.hypot(target[0] - x, target[1] - y)
        init_heading_err = abs(_wrap_angle(math.atan2(target[1] - y, target[0] - x) - yaw))

        # 目标靠近时平滑减速；目标在后方时压低速度收益避免背离目标加速
        if true_dist_goal < cfg.slow_down_dist:
            v_ref = min(cfg.v_max, max(0.0, cfg.approach_gain * true_dist_goal))
        else:
            v_ref = cfg.v_max
        heading_scale = max(0.0, math.cos(init_heading_err))
        v_ref = v_ref * (heading_scale if init_heading_err > math.pi * 0.45 else 1.0)

        v_samples = _linspace(v_lo, v_hi, cfg.v_samples)
        w_samples = _linspace(w_lo, w_hi, cfg.w_samples)
        # 显式补入 0 角速度档位，确保直线场景能精确输出直行无抖动指令
        if w_lo <= 0.0 <= w_hi and all(abs(ws) > 1e-9 for ws in w_samples):
            w_samples.append(0.0)
        # 若窗口覆盖零速度，补入 v_lo=0 以便死胡同或大偏角下可原地转向或安全驻停
        if v_lo <= 0.0 <= v_hi and all(abs(vs) > 1e-9 for vs in v_samples):
            v_samples.append(0.0)

        # ---- 4. 轨迹 Rollout、碰撞过滤与三项代价评分 ----
        best_cmd: tuple[float, float] | None = None
        best_score: TrajectoryScore | None = None
        best_traj: list[tuple[float, float, float]] = []
        pose_tuple = (x, y, yaw)

        # 预判断直行探测是否遇障；仅在局部存在障碍时才施加一致转向微偏置以防对称抖动
        straight_arc = self._probe_arc_free_distance(
            pose_tuple, max(v_cur, 0.35), 0.0, points, circles, boxes, active_costmap
        )
        obstacle_ahead = straight_arc < cfg.free_space_horizon * 0.99

        for vc in v_samples:
            for wc in w_samples:
                self.last_candidates_count += 1
                traj = self.rollout_trajectory(pose_tuple, vc, wc)
                feasible, min_clr, soft_norm = self._evaluate_trajectory_safety(
                    traj, vc, points, circles, boxes, active_costmap
                )
                if not feasible:
                    continue
                self.last_feasible_count += 1
                arc_free = self._probe_arc_free_distance(
                    pose_tuple, vc, wc, points, circles, boxes, active_costmap
                )
                score = self.score_trajectory(
                    traj=traj,
                    v=vc,
                    target=target,
                    start_dist_to_target=start_dist_to_target,
                    v_ref=v_ref,
                    min_clearance=min_clr,
                    max_soft_norm=soft_norm,
                    arc_free_dist=arc_free,
                )
                # 仅在障碍位于前方时，对与上一拍同向绕障给予极小平局打破量，消除左右振荡
                tie_bias = (
                    -1e-3
                    if (obstacle_ahead and wc * self._last_turn_sign > 0.0)
                    else 0.0
                )
                rank_cost = score.total_cost + tie_bias
                if best_score is None or rank_cost < best_score.total_cost + (
                    -1e-3
                    if (obstacle_ahead and best_cmd is not None and best_cmd[1] * self._last_turn_sign > 0.0)
                    else 0.0
                ):
                    best_score = score
                    best_cmd = (vc, wc)
                    best_traj = traj

        # ---- 5. 安全急停兜底 ----
        if best_cmd is None or best_score is None:
            return self._emergency_stop("EMERGENCY_STOP")

        out_v = _clamp(best_cmd[0], cfg.v_min, cfg.v_max)
        out_w = _clamp(best_cmd[1], -cfg.w_max, cfg.w_max)
        if not (math.isfinite(out_v) and math.isfinite(out_w)):
            return self._emergency_stop("EMERGENCY_STOP")
        if obstacle_ahead and abs(out_w) > 0.05:
            self._last_turn_sign = 1.0 if out_w > 0.0 else -1.0

        self.last_status = "TRACKING"
        self.last_trajectory = best_traj
        self.last_score = best_score
        self.last_min_clearance = best_score.min_clearance
        return (out_v, out_w)
