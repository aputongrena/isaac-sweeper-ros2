"""GPU 批量向量化 MPPI（Model Predictive Path Integral）采样控制器。

支持双后端无缝切换：
1. PyTorch CUDA 后端（backend="torch" / "cuda" / "auto"）：
   - 在 GPU（例如 RTX 5090）上对 [B, K, T] 批量环境 × 并行采样轨迹全向量化推进；
   - 支持单环境 256 / 1024 / 4096+ 条并行采样轨迹，以及 B 个并行环境的吞吐压力基准；
   - 若请求 cuda 但当前环境无 GPU/PyTorch，会抛出明确提示，或通过 auto 自动回退到 NumPy。
2. 纯 NumPy CPU 回退后端（backend="numpy"）：
   - 数学公式、参数校验、约束边界与 CUDA 版严格一致，确保无 GPU 的 CI 100% 可跑。

动力学与安全特性：
- 严格对齐 DWA 与仿真端的差速轮运动学边界（v_min/v_max、w_max、max_accel_v/decel_v/accel_w）；
- 对动态行人 (x, y, r, vx, vy) 仅基于当前瞬时观测速度做因果恒速外推，并叠加随预测时长增长的
  不确定性缓冲（zero oracle peeking）；
- 内置双峰防撞保护：当障碍迎面而来导致左右分流采样均值落入碰撞区时，自动回退到代价最低的无碰单条采样；
  全部采样均在近期碰撞时触发安全急停（EMERGENCY_STOP）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
except Exception:  # pragma: no cover - 无 torch 的离线 CI 走此分支
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False

from dwa_local_planner import Costmap2D, _is_finite_pair

VALID_BACKENDS = ("auto", "numpy", "cpu", "torch", "cuda")


@dataclass(frozen=True)
class MPPIConfig:
    """MPPI 采样控制器配置参数（默认速度与车体半径对齐 DWAConfig）。"""

    # 速度与角速度物理边界
    v_max: float = 0.70          # m/s，最大前进线速度
    v_min: float = 0.0           # m/s，最小线速度（默认禁止倒车）
    w_max: float = 1.10          # rad/s，最大角速度幅值

    # 加减速度动力学约束
    max_accel_v: float = 1.00    # m/s^2，最大线加速度
    max_decel_v: float = 1.50    # m/s^2，最大线减速度
    max_accel_w: float = 2.20    # rad/s^2，最大角加速度

    # 控制与采样时域参数
    dt: float = 0.10             # s，控制执行周期
    sim_dt: float = 0.10         # s，前向滚动预测步长
    horizon_steps: int = 20      # 前向滚动步数（20 * 0.10 = 2.0 s 预测视野）
    num_samples: int = 1024      # 并行采样轨迹数 K（如 256 / 1024 / 4096）
    lambda_temp: float = 2.20    # 信息论 Softmax 温度系数 λ（越小越聚焦最优绕行模态）

    # 采样噪声与时间相关性
    sigma_v: float = 0.24        # m/s，线速度扰动标准差
    sigma_w: float = 0.65        # rad/s，角速度扰动标准差
    noise_corr: float = 0.55     # [0, 0.98) 时间低通相关系数，抑制高频锯齿抖动

    # 机器人几何与动态预测安全参数
    robot_radius: float = 0.17          # m，机器人等效外接圆半径
    safety_margin: float = 0.08         # m，静态/动态通用额外安全净距
    dynamic_margin_growth: float = 0.025  # m/s，随预测时长增加的动态行人不确定性膨胀
    clearance_band: float = 0.55        # m，指数软排斥缓冲带宽度（平衡避让裕度与家具走廊通过率）
    clearance_decay: float = 4.5        # 1/m，软排斥衰减率

    # 路径跟踪与停靠参数
    lookahead_dist: float = 0.85   # m，局部前瞻目标距离
    goal_tolerance: float = 0.28   # m，到点判定半径
    slow_down_dist: float = 0.85   # m，减速停靠区距离阈值
    approach_gain: float = 0.85    # 1/s，减速区参考速度系数

    # 综合代价权重
    collision_penalty: float = 320.0   # 碰撞重罚（叠加在每个发生侵入的时间步）
    early_collision_boost: float = 2.5 # 近期步碰撞权重放大系数
    weight_goal: float = 4.2           # 距前瞻目标距离代价
    weight_path: float = 2.4           # 偏离全局路径折线代价
    weight_clearance: float = 16.0     # 近障指数排斥代价
    weight_costmap: float = 10.0       # 静态膨胀代价图软代价
    weight_speed: float = 3.2          # 速度跟踪代价
    weight_smooth_v: float = 2.0       # 线速度变化平滑代价
    weight_smooth_w: float = 2.8       # 角速度变化平滑代价
    weight_ang_vel: float = 0.45       # 大角速度能耗正则
    weight_terminal_goal: float = 14.0 # 末态到前瞻目标距离权重
    weight_terminal_yaw: float = 3.2   # 末态航向对准权重
    weight_action_reg: float = 0.08    # 标准 MPPI 控制扰动惩罚权重

    # 工程与可视化选项
    emergency_horizon_steps: int = 3   # 紧急检查步数：最优加权轨迹在此窗口内必碰则触发双峰回退或急停
    record_fan_count: int = 24         # 可视化导出的代表性采样轨迹条数
    seed: int | None = 42              # 随机种子（None 表示不固定）


@dataclass(frozen=True)
class ParsedObstacles:
    """分类清洗后的静态与动态障碍集合（全部为 float64 元组列表）。"""

    points: list[tuple[float, float]]
    static_circles: list[tuple[float, float, float]]
    boxes: list[tuple[float, float, float, float]]
    dynamic_circles: list[tuple[float, float, float, float, float]]  # (x, y, r, vx, vy)


def _wrap_angle_scalar(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp_scalar(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _validate_mppi_config(cfg: MPPIConfig) -> None:
    """严格校验 MPPIConfig 所有数值参数与范围。"""
    nums = (
        cfg.v_max, cfg.v_min, cfg.w_max,
        cfg.max_accel_v, cfg.max_decel_v, cfg.max_accel_w,
        cfg.dt, cfg.sim_dt, cfg.lambda_temp,
        cfg.sigma_v, cfg.sigma_w, cfg.noise_corr,
        cfg.robot_radius, cfg.safety_margin, cfg.dynamic_margin_growth,
        cfg.clearance_band, cfg.clearance_decay,
        cfg.lookahead_dist, cfg.goal_tolerance, cfg.slow_down_dist, cfg.approach_gain,
        cfg.collision_penalty, cfg.early_collision_boost,
        cfg.weight_goal, cfg.weight_path, cfg.weight_clearance, cfg.weight_costmap,
        cfg.weight_speed, cfg.weight_smooth_v, cfg.weight_smooth_w, cfg.weight_ang_vel,
        cfg.weight_terminal_goal, cfg.weight_terminal_yaw, cfg.weight_action_reg,
    )
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in nums):
        raise ValueError("MPPIConfig 数值参数必须为有限实数")
    if cfg.v_max <= 0.0:
        raise ValueError("MPPIConfig.v_max 必须大于 0")
    if cfg.v_min > cfg.v_max:
        raise ValueError("MPPIConfig.v_min 不能大于 v_max")
    if cfg.w_max <= 0.0:
        raise ValueError("MPPIConfig.w_max 必须大于 0")
    if cfg.max_accel_v <= 0.0 or cfg.max_decel_v <= 0.0 or cfg.max_accel_w <= 0.0:
        raise ValueError("MPPIConfig 加减速度上限必须全部大于 0")
    if cfg.dt <= 0.0 or cfg.sim_dt <= 0.0:
        raise ValueError("MPPIConfig dt / sim_dt 必须大于 0")
    if isinstance(cfg.horizon_steps, bool) or cfg.horizon_steps < 1:
        raise ValueError("MPPIConfig.horizon_steps 至少为 1")
    if isinstance(cfg.num_samples, bool) or cfg.num_samples < 1:
        raise ValueError("MPPIConfig.num_samples 至少为 1")
    if cfg.lambda_temp <= 0.0:
        raise ValueError("MPPIConfig.lambda_temp 必须大于 0")
    if cfg.sigma_v < 0.0 or cfg.sigma_w < 0.0:
        raise ValueError("MPPIConfig 采样标准差不能为负数")
    if not (0.0 <= cfg.noise_corr < 1.0):
        raise ValueError("MPPIConfig.noise_corr 必须位于 [0.0, 1.0) 区间")
    if cfg.robot_radius < 0.0 or cfg.safety_margin < 0.0 or cfg.dynamic_margin_growth < 0.0:
        raise ValueError("MPPIConfig 半径、安全裕度与动态增长率不能为负数")
    if cfg.clearance_band <= 0.0 or cfg.clearance_decay <= 0.0:
        raise ValueError("MPPIConfig 缓冲带宽度与衰减率必须大于 0")
    if cfg.collision_penalty <= 0.0 or cfg.early_collision_boost < 0.0:
        raise ValueError("MPPIConfig 碰撞惩罚参数非法")
    non_neg_weights = (
        cfg.weight_goal, cfg.weight_path, cfg.weight_clearance, cfg.weight_costmap,
        cfg.weight_speed, cfg.weight_smooth_v, cfg.weight_smooth_w, cfg.weight_ang_vel,
        cfg.weight_terminal_goal, cfg.weight_terminal_yaw, cfg.weight_action_reg,
        cfg.goal_tolerance,
    )
    if any(w < 0.0 for w in non_neg_weights):
        raise ValueError("MPPIConfig 各项代价权重与目标容差不能为负数")
    if isinstance(cfg.emergency_horizon_steps, bool) or cfg.emergency_horizon_steps < 1:
        raise ValueError("MPPIConfig.emergency_horizon_steps 至少为 1")
    if isinstance(cfg.record_fan_count, bool) or cfg.record_fan_count < 0:
        raise ValueError("MPPIConfig.record_fan_count 不能为负数")


def parse_obstacles_with_velocity(obstacles: Any) -> ParsedObstacles:
    """解析障碍列表，自动识别点(2)、静态圆(3)、AABB盒(4)与带速度动态圆(5)。"""
    points: list[tuple[float, float]] = []
    static_circles: list[tuple[float, float, float]] = []
    boxes: list[tuple[float, float, float, float]] = []
    dynamic_circles: list[tuple[float, float, float, float, float]] = []

    if obstacles is None or isinstance(obstacles, (str, bytes)):
        return ParsedObstacles(points, static_circles, boxes, dynamic_circles)
    try:
        iterator = iter(obstacles)
    except TypeError:
        return ParsedObstacles(points, static_circles, boxes, dynamic_circles)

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
                    static_circles.append((ox, oy, max(0.0, rad)))
            elif n == 4:
                x0, x1, y0, y1 = (float(item[k]) for k in range(4))
                if all(math.isfinite(v) for v in (x0, x1, y0, y1)):
                    boxes.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
            elif n == 5:
                ox, oy, rad, vx, vy = (float(item[k]) for k in range(5))
                if all(math.isfinite(v) for v in (ox, oy, rad, vx, vy)):
                    dynamic_circles.append((ox, oy, max(0.0, rad), vx, vy))
        except (TypeError, ValueError):
            continue

    return ParsedObstacles(points, static_circles, boxes, dynamic_circles)


def resolve_backend(requested: str) -> str:
    """将用户请求的 backend 参数解析为最终可执行后端（'cuda' / 'torch_cpu' / 'numpy'）。"""
    req = requested.lower().strip()
    if req not in VALID_BACKENDS:
        raise ValueError(f"不支持的 MPPI backend: {requested!r}，可选 {VALID_BACKENDS}")
    if req == "auto":
        if TORCH_AVAILABLE and CUDA_AVAILABLE:
            return "cuda"
        return "numpy"
    if req in ("numpy", "cpu"):
        return "numpy"
    if req == "torch":
        if not TORCH_AVAILABLE:
            raise RuntimeError("当前环境未安装 PyTorch，无法使用 backend='torch'，请使用 backend='numpy'。")
        return "cuda" if CUDA_AVAILABLE else "torch_cpu"
    if req == "cuda":
        if not TORCH_AVAILABLE:
            raise RuntimeError("当前环境未安装 PyTorch，无法使用 backend='cuda'。")
        if not CUDA_AVAILABLE:
            raise RuntimeError("当前环境 CUDA 不可用，无法使用 backend='cuda'，请回退 backend='numpy'。")
        return "cuda"
    return "numpy"


def _select_lookahead_and_subpath(
    x: float,
    y: float,
    path: list[tuple[float, float]],
    lookahead_dist: float,
    max_path_pts: int = 24,
) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """选取全局路径前瞻点，并截取局部参考折线段供跟踪误差计算。"""
    n = len(path)
    best_idx = 0
    best_d2 = math.inf
    for k, (px, py) in enumerate(path):
        d2 = (px - x) ** 2 + (py - y) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_idx = k

    chosen_idx = n - 1
    for k in range(best_idx, n):
        if math.hypot(path[k][0] - x, path[k][1] - y) >= lookahead_dist:
            chosen_idx = k
            break

    end_idx = min(n, max(chosen_idx + 4, best_idx + max_path_pts))
    sub = path[best_idx:end_idx]
    if not sub:
        sub = [path[-1]]
    return path[chosen_idx], sub


def _build_correlated_noise_np(
    rng: np.random.Generator,
    shape_bkt: tuple[int, int, int],
    sigma_v: float,
    sigma_w: float,
    noise_corr: float,
) -> np.ndarray:
    """生成时间低通相关的高斯控制扰动 [B, K, T, 2]（NumPy 精确平稳 AR(1)）。"""
    b, k, t = shape_bkt
    raw = rng.standard_normal((b, k, t, 2), dtype=np.float32)
    raw[..., 0] *= np.float32(sigma_v)
    raw[..., 1] *= np.float32(sigma_w)
    if noise_corr <= 0.0 or t <= 1:
        return raw
    rho = np.float32(noise_corr)
    scale = np.float32(math.sqrt(max(1e-6, 1.0 - noise_corr * noise_corr)))
    out = np.empty_like(raw)
    out[:, :, 0, :] = raw[:, :, 0, :]
    for step in range(1, t):
        out[:, :, step, :] = rho * out[:, :, step - 1, :] + scale * raw[:, :, step, :]
    return out


def _build_correlated_noise_torch(
    generator: Any,
    shape_bkt: tuple[int, int, int],
    sigma_v: float,
    sigma_w: float,
    noise_corr: float,
    device: Any,
    dtype: Any,
) -> Any:
    """在 PyTorch 设备（CUDA/CPU）上生成时间低通相关高斯扰动 [B, K, T, 2]。"""
    b, k, t = shape_bkt
    raw = torch.randn((b, k, t, 2), generator=generator, device=device, dtype=dtype)
    sig = torch.tensor([sigma_v, sigma_w], device=device, dtype=dtype)
    raw = raw * sig
    if noise_corr <= 0.0 or t <= 1:
        return raw
    scale = math.sqrt(max(1e-6, 1.0 - noise_corr * noise_corr))
    slices = [raw[:, :, 0, :]]
    prev = slices[0]
    for step in range(1, t):
        cur = noise_corr * prev + scale * raw[:, :, step, :]
        slices.append(cur)
        prev = cur
    return torch.stack(slices, dim=2)


def _costmap_lookup_np(
    xs: np.ndarray,
    ys: np.ndarray,
    grid: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    lethal_cost: float,
) -> np.ndarray:
    """向量化 NumPy 栅格代价查询，越界视为 lethal_cost。"""
    h, w = grid.shape
    ix = np.floor((xs - origin_x) / resolution).astype(np.int64)
    jy = np.floor((ys - origin_y) / resolution).astype(np.int64)
    valid = (ix >= 0) & (ix < w) & (jy >= 0) & (jy < h)
    ix_c = np.clip(ix, 0, w - 1)
    jy_c = np.clip(jy, 0, h - 1)
    vals = grid[jy_c, ix_c]
    vals = np.where(valid, vals, lethal_cost)
    return vals


def _build_anchor_controls_np(cfg: MPPIConfig, t_n: int) -> np.ndarray:
    """构建 7 条确定性结构化避障锚点控制序列 [7, T, 2]（左/右急转、缓转、原地慢旋、急刹）。"""
    v_max = cfg.v_max
    w_max = cfg.w_max
    maneuvers = (
        (0.50 * v_max, +w_max),
        (0.50 * v_max, -w_max),
        (0.80 * v_max, +0.55 * w_max),
        (0.80 * v_max, -0.55 * w_max),
        (0.12 * v_max, +w_max),
        (0.12 * v_max, -w_max),
        (max(cfg.v_min, 0.0), 0.0),
    )
    anchors = np.empty((len(maneuvers), t_n, 2), dtype=np.float32)
    for i, (vv, ww) in enumerate(maneuvers):
        anchors[i, :, 0] = np.float32(_clamp_scalar(vv, cfg.v_min, cfg.v_max))
        anchors[i, :, 1] = np.float32(_clamp_scalar(ww, -cfg.w_max, cfg.w_max))
    return anchors


def _build_anchor_controls_torch(cfg: MPPIConfig, t_n: int, device: Any, dtype: Any) -> Any:
    """在 PyTorch 设备上构建与 NumPy 完全一致的 7 条避障锚点控制序列 [7, T, 2]。"""
    return torch.from_numpy(_build_anchor_controls_np(cfg, t_n)).to(device=device, dtype=dtype)


class MPPIController:
    """支持 CUDA 批量并行与纯 NumPy 回退的差速轮 MPPI 局部规划控制器。"""

    def __init__(
        self,
        config: MPPIConfig | None = None,
        *,
        backend: str = "auto",
        device: str | None = None,
    ) -> None:
        cfg = config if config is not None else MPPIConfig()
        _validate_mppi_config(cfg)
        self.cfg = cfg
        self.backend = resolve_backend(backend)
        if self.backend == "cuda":
            self.device = torch.device(device if device is not None else "cuda:0")
            self._dtype = torch.float32
        elif self.backend == "torch_cpu":
            self.device = torch.device("cpu")
            self._dtype = torch.float32
        else:
            self.device = None
            self._dtype = np.float32

        self._np_rng = np.random.default_rng(cfg.seed)
        self._torch_gen = None
        if self.backend in ("cuda", "torch_cpu"):
            self._torch_gen = torch.Generator(device=self.device)
            if cfg.seed is not None:
                self._torch_gen.manual_seed(int(cfg.seed))

        # 热启动名义控制序列（单环境形状 [T, 2]）
        self._nominal_np: np.ndarray = np.zeros((cfg.horizon_steps, 2), dtype=np.float32)
        self._nominal_torch: Any = (
            torch.zeros((1, cfg.horizon_steps, 2), device=self.device, dtype=self._dtype)
            if self.backend in ("cuda", "torch_cpu")
            else None
        )

        # 缓存最近一次静态代价图与静态几何障碍张量，避免每步重复 CPU→GPU 传输
        self._cached_cm_obj: Costmap2D | None = None
        self._cached_cm_np: np.ndarray | None = None
        self._cached_cm_torch: Any = None
        self._cached_sc_key: tuple[Any, ...] | None = None
        self._cached_sc_torch: Any = None
        self._cached_bx_key: tuple[Any, ...] | None = None
        self._cached_bx_torch: Any = None
        self._anchors_np: np.ndarray = _build_anchor_controls_np(cfg, cfg.horizon_steps)
        self._anchors_torch: Any = (
            _build_anchor_controls_torch(cfg, cfg.horizon_steps, self.device, self._dtype)
            if self.backend in ("cuda", "torch_cpu")
            else None
        )

        # 供调试、基准、可视化与单元测试读取的最近一次状态
        self.last_status: str = "IDLE"
        self.last_trajectory: list[tuple[float, float, float]] = []
        self.last_rollouts: list[dict[str, Any]] = []
        self.last_min_clearance: float = math.inf
        self.last_best_cost: float = math.inf
        self.last_feasible_ratio: float = 1.0
        self.last_bimodal_fallback: bool = False
        self.last_num_samples: int = cfg.num_samples

    def reset(self) -> None:
        """清空热启动序列与历史可视化状态（切换场景时必须调用防止串扰）。"""
        self._nominal_np.fill(0.0)
        if self._nominal_torch is not None:
            self._nominal_torch.zero_()
        self.last_status = "IDLE"
        self.last_trajectory = []
        self.last_rollouts = []
        self.last_min_clearance = math.inf
        self.last_best_cost = math.inf
        self.last_feasible_ratio = 1.0
        self.last_bimodal_fallback = False

    def _get_costmap_cache(self, costmap: Costmap2D | None) -> tuple[Any, Any]:
        """缓存 Costmap2D 浮点矩阵（避免重复 CPU→GPU 传输）。"""
        if costmap is None or costmap.height == 0 or costmap.width == 0:
            return None, None
        if self._cached_cm_obj is not costmap:
            arr = np.asarray(costmap.data, dtype=np.float32)
            # 非法值/NaN 视作致死，未知(<0)视作 unknown_cost（与 Costmap2D.get_cost 语义一致）
            arr = np.where(np.isfinite(arr), arr, np.float32(costmap.lethal_cost))
            arr = np.where(arr < 0.0, np.float32(costmap.unknown_cost), arr)
            self._cached_cm_obj = costmap
            self._cached_cm_np = arr
            if self.backend in ("cuda", "torch_cpu"):
                self._cached_cm_torch = torch.from_numpy(arr).to(device=self.device, dtype=self._dtype)
            else:
                self._cached_cm_torch = None
        return self._cached_cm_np, self._cached_cm_torch

    def _emergency_stop(self, status: str) -> tuple[float, float]:
        """安全急停兜底并清空旧预测弧。"""
        self.last_status = status
        self.last_trajectory = []
        self.last_rollouts = []
        self.last_min_clearance = math.inf
        self.last_best_cost = math.inf
        self.last_feasible_ratio = 0.0
        self.last_bimodal_fallback = False
        self._nominal_np.fill(0.0)
        if self._nominal_torch is not None:
            self._nominal_torch.zero_()
        return (0.0, 0.0)

    def _rollout_single_seq_np(
        self,
        pose: tuple[float, float, float],
        seq: np.ndarray,
        parsed: ParsedObstacles,
        costmap: Costmap2D | None,
        cm_np: np.ndarray | None,
    ) -> tuple[list[tuple[float, float, float]], bool, bool, float]:
        """对单条控制序列 [T, 2] 做确定性前向滚动并返回 (轨迹, 是否近期碰撞, 是否全时域碰撞, 全程最小净距)。"""
        cfg = self.cfg
        dt = cfg.sim_dt
        x, y, yaw = pose
        traj: list[tuple[float, float, float]] = [(x, y, yaw)]
        early_coll = False
        any_coll = False
        min_clr = math.inf
        has_geo = bool(parsed.points or parsed.static_circles or parsed.boxes or parsed.dynamic_circles)

        for step in range(seq.shape[0]):
            v = float(seq[step, 0])
            w = float(seq[step, 1])
            if abs(w) < 1e-5:
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt
            else:
                nyaw = yaw + w * dt
                r = v / w
                x += r * (math.sin(nyaw) - math.sin(yaw))
                y += r * (math.cos(yaw) - math.cos(nyaw))
                yaw = _wrap_angle_scalar(nyaw)
            traj.append((x, y, yaw))
            sim_t = (step + 1) * dt
            margin = cfg.safety_margin
            if has_geo:
                clr = math.inf
                for ox, oy in parsed.points:
                    d = math.hypot(x - ox, y - oy) - cfg.robot_radius
                    if d < clr:
                        clr = d
                for ox, oy, rad in parsed.static_circles:
                    d = math.hypot(x - ox, y - oy) - rad - cfg.robot_radius
                    if d < clr:
                        clr = d
                for x0, x1, y0, y1 in parsed.boxes:
                    dx = max(x0 - x, 0.0, x - x1)
                    dy = max(y0 - y, 0.0, y - y1)
                    d = math.hypot(dx, dy) - cfg.robot_radius
                    if d < clr:
                        clr = d
                dyn_margin = margin + cfg.dynamic_margin_growth * sim_t
                for ox, oy, rad, vx, vy in parsed.dynamic_circles:
                    px = ox + vx * sim_t
                    py = oy + vy * sim_t
                    d = math.hypot(x - px, y - py) - rad - cfg.robot_radius
                    if d < clr:
                        clr = d
                    if d <= dyn_margin:
                        any_coll = True
                        if step < cfg.emergency_horizon_steps:
                            early_coll = True
                if clr < min_clr:
                    min_clr = clr
                if clr <= margin:
                    any_coll = True
                    if step < cfg.emergency_horizon_steps:
                        early_coll = True
            if costmap is not None and cm_np is not None:
                c = float(_costmap_lookup_np(
                    np.array([x], dtype=np.float32),
                    np.array([y], dtype=np.float32),
                    cm_np,
                    costmap.origin_x,
                    costmap.origin_y,
                    costmap.resolution,
                    costmap.lethal_cost,
                )[0])
                if c >= costmap.lethal_cost:
                    any_coll = True
                    if step < cfg.emergency_horizon_steps:
                        early_coll = True
        return traj, early_coll, any_coll, min_clr

    def _compute_numpy_single(
        self,
        pose: tuple[float, float, float],
        vel: tuple[float, float],
        target: tuple[float, float],
        subpath: list[tuple[float, float]],
        v_ref: float,
        parsed: ParsedObstacles,
        costmap: Costmap2D | None,
        cm_np: np.ndarray | None,
        *,
        external_noise: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """纯 NumPy 向量化单环境 MPPI 求解（数学逻辑与 CUDA 后端严格一致）。"""
        cfg = self.cfg
        k_n = cfg.num_samples
        t_n = cfg.horizon_steps
        dt = np.float32(cfg.sim_dt)
        x0, y0, yaw0 = pose
        v_cur, w_cur = vel
        tx, ty = target

        # 热启动左移一拍
        nom = np.empty((t_n, 2), dtype=np.float32)
        if t_n > 1:
            nom[:-1] = self._nominal_np[1:]
            nom[-1] = self._nominal_np[-1] * np.float32(0.5)
        else:
            nom[:] = self._nominal_np

        if external_noise is not None:
            noise = np.asarray(external_noise, dtype=np.float32)
            if noise.ndim == 3:
                noise = noise[None, ...]
            k_n = noise.shape[1]
        else:
            noise = _build_correlated_noise_np(
                self._np_rng, (1, k_n, t_n), cfg.sigma_v, cfg.sigma_w, cfg.noise_corr
            )
            # 保留 k=0 为无扰动名义序列（k>=4），确保优质路径不因纯随机噪声丢失
            if k_n >= 4:
                noise[0, 0, :, :] = 0.0

        u_raw = nom[None, :, :] + noise[0]  # [K, T, 2]
        # 注入 7 条确定性避障锚点（左/右急转、缓转、慢旋、急刹），保证迎面行人/窄道绝不漏采逃生弧
        if external_noise is None and k_n >= 16:
            n_anc = self._anchors_np.shape[0]
            u_raw[1 : 1 + n_anc] = self._anchors_np
        # 严格执行硬件上限与逐拍加减速度约束
        v_lo_hw, v_hi_hw = np.float32(cfg.v_min), np.float32(cfg.v_max)
        w_lim_hw = np.float32(cfg.w_max)
        dv_dn = np.float32(cfg.max_decel_v * cfg.dt)
        dv_up = np.float32(cfg.max_accel_v * cfg.dt)
        dw_lim = np.float32(cfg.max_accel_w * cfg.dt)

        u = np.empty_like(u_raw)
        prev_v = np.full(k_n, _clamp_scalar(v_cur, cfg.v_min, cfg.v_max), dtype=np.float32)
        prev_w = np.full(k_n, _clamp_scalar(w_cur, -cfg.w_max, cfg.w_max), dtype=np.float32)
        xs = np.full(k_n, x0, dtype=np.float32)
        ys = np.full(k_n, y0, dtype=np.float32)
        yaws = np.full(k_n, yaw0, dtype=np.float32)

        traj_x = np.empty((k_n, t_n + 1), dtype=np.float32)
        traj_y = np.empty((k_n, t_n + 1), dtype=np.float32)
        traj_x[:, 0] = xs
        traj_y[:, 0] = ys

        costs = np.zeros(k_n, dtype=np.float32)
        collided = np.zeros(k_n, dtype=bool)
        min_clr_all = np.full(k_n, np.inf, dtype=np.float32)

        path_arr = np.asarray(subpath, dtype=np.float32)  # [P, 2]
        pts_arr = np.asarray(parsed.points, dtype=np.float32) if parsed.points else None
        sc_arr = np.asarray(parsed.static_circles, dtype=np.float32) if parsed.static_circles else None
        box_arr = np.asarray(parsed.boxes, dtype=np.float32) if parsed.boxes else None
        dyn_arr = np.asarray(parsed.dynamic_circles, dtype=np.float32) if parsed.dynamic_circles else None

        rob_r = np.float32(cfg.robot_radius)
        margin_base = np.float32(cfg.safety_margin)
        dyn_growth = np.float32(cfg.dynamic_margin_growth)
        inv_v_max = np.float32(1.0 / max(cfg.v_max, 1e-6))
        inv_w_max = np.float32(1.0 / max(cfg.w_max, 1e-6))
        inv_sig2_v = np.float32(1.0 / max(cfg.sigma_v ** 2, 1e-6)) if cfg.sigma_v > 1e-6 else np.float32(0.0)
        inv_sig2_w = np.float32(1.0 / max(cfg.sigma_w ** 2, 1e-6)) if cfg.sigma_w > 1e-6 else np.float32(0.0)

        for step in range(t_n):
            vt = np.clip(u_raw[:, step, 0], np.maximum(v_lo_hw, prev_v - dv_dn), np.minimum(v_hi_hw, prev_v + dv_up))
            wt = np.clip(u_raw[:, step, 1], np.maximum(-w_lim_hw, prev_w - dw_lim), np.minimum(w_lim_hw, prev_w + dw_lim))
            u[:, step, 0] = vt
            u[:, step, 1] = wt

            # 精确圆弧积分（避免 |w| 接近 0 时除零）
            abs_w = np.abs(wt)
            small = abs_w < 1e-5
            safe_w = np.where(small, np.float32(1.0), wt)
            nyaw = yaws + wt * dt
            arc_r = vt / safe_w
            dx_lin = vt * np.cos(yaws) * dt
            dy_lin = vt * np.sin(yaws) * dt
            dx_arc = arc_r * (np.sin(nyaw) - np.sin(yaws))
            dy_arc = arc_r * (np.cos(yaws) - np.cos(nyaw))
            xs = xs + np.where(small, dx_lin, dx_arc)
            ys = ys + np.where(small, dy_lin, dy_arc)
            yaws = np.arctan2(np.sin(nyaw), np.cos(nyaw))
            traj_x[:, step + 1] = xs
            traj_y[:, step + 1] = ys

            sim_t = np.float32((step + 1) * cfg.sim_dt)
            step_boost = np.float32(1.0 + cfg.early_collision_boost * (1.0 - step / max(1, t_n)))

            # 计算与全部障碍物的最小表面净距
            clr = np.full(k_n, np.inf, dtype=np.float32)
            step_hit = np.zeros(k_n, dtype=bool)
            if pts_arr is not None:
                d_pts = np.hypot(xs[:, None] - pts_arr[None, :, 0], ys[:, None] - pts_arr[None, :, 1]) - rob_r
                c_pt = d_pts.min(axis=1)
                clr = np.minimum(clr, c_pt)
                step_hit |= c_pt <= margin_base
            if sc_arr is not None:
                d_sc = np.hypot(xs[:, None] - sc_arr[None, :, 0], ys[:, None] - sc_arr[None, :, 1]) - sc_arr[None, :, 2] - rob_r
                c_sc = d_sc.min(axis=1)
                clr = np.minimum(clr, c_sc)
                step_hit |= c_sc <= margin_base
            if box_arr is not None:
                dx_b = np.maximum(np.maximum(box_arr[None, :, 0] - xs[:, None], 0.0), xs[:, None] - box_arr[None, :, 1])
                dy_b = np.maximum(np.maximum(box_arr[None, :, 2] - ys[:, None], 0.0), ys[:, None] - box_arr[None, :, 3])
                c_bx = (np.hypot(dx_b, dy_b) - rob_r).min(axis=1)
                clr = np.minimum(clr, c_bx)
                step_hit |= c_bx <= margin_base
            if dyn_arr is not None:
                px_d = dyn_arr[None, :, 0] + dyn_arr[None, :, 3] * sim_t
                py_d = dyn_arr[None, :, 1] + dyn_arr[None, :, 4] * sim_t
                d_dy = np.hypot(xs[:, None] - px_d, ys[:, None] - py_d) - dyn_arr[None, :, 2] - rob_r
                c_dy = d_dy.min(axis=1)
                dyn_margin = margin_base + dyn_growth * sim_t
                clr = np.minimum(clr, c_dy)
                step_hit |= c_dy <= dyn_margin

            min_clr_all = np.minimum(min_clr_all, clr)

            # 静态膨胀代价图软代价与致死判定
            if costmap is not None and cm_np is not None:
                cm_val = _costmap_lookup_np(
                    xs, ys, cm_np, costmap.origin_x, costmap.origin_y, costmap.resolution, costmap.lethal_cost
                )
                step_hit |= cm_val >= costmap.lethal_cost
                soft_norm = np.clip(cm_val / max(costmap.soft_cost_scale, 1.0), 0.0, 1.0)
                costs += np.float32(cfg.weight_costmap) * soft_norm

            # 碰撞重罚 + 近障指数软排斥代价
            collided |= step_hit
            costs += np.where(step_hit, np.float32(cfg.collision_penalty) * step_boost, np.float32(0.0))
            in_band = np.isfinite(clr) & (clr < (margin_base + np.float32(cfg.clearance_band)))
            if np.any(in_band):
                excess = np.maximum(np.float32(0.0), clr - margin_base)
                rep = np.exp(-np.float32(cfg.clearance_decay) * excess)
                costs += np.where(in_band, np.float32(cfg.weight_clearance) * rep, np.float32(0.0))

            # 目标距离 + 参考折线偏离 + 速度/平滑代价
            d_goal = np.hypot(xs - tx, ys - ty)
            d_path = np.hypot(xs[:, None] - path_arr[None, :, 0], ys[:, None] - path_arr[None, :, 1]).min(axis=1)
            costs += np.float32(cfg.weight_goal) * d_goal
            costs += np.float32(cfg.weight_path) * d_path
            costs += np.float32(cfg.weight_speed) * ((vt - np.float32(v_ref)) * inv_v_max) ** 2
            costs += np.float32(cfg.weight_smooth_v) * ((vt - prev_v) * inv_v_max) ** 2
            costs += np.float32(cfg.weight_smooth_w) * ((wt - prev_w) * inv_w_max) ** 2
            costs += np.float32(cfg.weight_ang_vel) * (wt * inv_w_max) ** 2

            if cfg.weight_action_reg > 0.0:
                reg = nom[step, 0] * (vt - nom[step, 0]) * inv_sig2_v + nom[step, 1] * (wt - nom[step, 1]) * inv_sig2_w
                costs += np.float32(cfg.weight_action_reg * cfg.lambda_temp) * reg

            prev_v = vt
            prev_w = wt

        # 末态目标距离与航向对准代价
        end_d = np.hypot(xs - tx, ys - ty)
        target_ang = np.arctan2(ty - ys, tx - xs)
        yaw_err = np.abs(np.arctan2(np.sin(target_ang - yaws), np.cos(target_ang - yaws))) / np.float32(math.pi)
        costs += np.float32(cfg.weight_terminal_goal) * end_d + np.float32(cfg.weight_terminal_yaw) * yaw_err

        # Softmax 信息论加权（优先无碰撞轨迹）
        safe_mask = ~collided
        feasible_count = int(np.sum(safe_mask))
        self.last_feasible_ratio = feasible_count / max(1, k_n)
        self.last_num_samples = k_n

        # 仅当存在无碰撞采样时对权重归一化（防止碰撞样本拉偏加权均值）
        if feasible_count > 0:
            score_for_w = np.where(safe_mask, costs, np.float32(np.inf))
        else:
            score_for_w = costs
        min_cost = float(np.min(score_for_w))
        shifted = np.clip((score_for_w - np.float32(min_cost)) / np.float32(cfg.lambda_temp), 0.0, 60.0)
        exp_w = np.where(np.isfinite(shifted), np.exp(-shifted), np.float32(0.0))
        w_sum = float(np.sum(exp_w))
        if w_sum <= 1e-12 or not math.isfinite(w_sum):
            weights = np.zeros(k_n, dtype=np.float32)
            weights[int(np.argmin(score_for_w))] = np.float32(1.0)
        else:
            weights = (exp_w / np.float32(w_sum)).astype(np.float32)

        u_star = np.tensordot(weights, u, axes=(0, 0))  # [T, 2]
        # 严格钳位首步及整条最优序列
        u_clipped = np.empty_like(u_star)
        pv, pw = _clamp_scalar(v_cur, cfg.v_min, cfg.v_max), _clamp_scalar(w_cur, -cfg.w_max, cfg.w_max)
        for step in range(t_n):
            nv = _clamp_scalar(float(u_star[step, 0]), max(cfg.v_min, pv - cfg.max_decel_v * cfg.dt), min(cfg.v_max, pv + cfg.max_accel_v * cfg.dt))
            nw = _clamp_scalar(float(u_star[step, 1]), max(-cfg.w_max, pw - cfg.max_accel_w * cfg.dt), min(cfg.w_max, pw + cfg.max_accel_w * cfg.dt))
            u_clipped[step, 0] = nv
            u_clipped[step, 1] = nw
            pv, pw = nv, nw

        # 双峰防撞保护（全时域校验）：若加权均值轨迹落入障碍分流碰撞区，
        # 自动切换到单条代价最低的安全采样（防止迎面行人左右分流均值直撞）；
        # 若近期必碰且无安全替代，则触发安全急停。
        opt_traj, opt_early_coll, opt_any_coll, opt_min_clr = self._rollout_single_seq_np(pose, u_clipped, parsed, costmap, cm_np)
        bimodal_fb = False
        chosen_seq = u_clipped
        if opt_any_coll:
            best_idx = int(np.argmin(score_for_w))
            cand_seq = u[best_idx]
            cand_traj, cand_early_coll, cand_any_coll, cand_min_clr = self._rollout_single_seq_np(pose, cand_seq, parsed, costmap, cm_np)
            if feasible_count > 0 and not cand_any_coll:
                chosen_seq = cand_seq
                opt_traj = cand_traj
                opt_min_clr = cand_min_clr
                bimodal_fb = True
            elif not cand_early_coll and cand_min_clr > opt_min_clr:
                chosen_seq = cand_seq
                opt_traj = cand_traj
                opt_min_clr = cand_min_clr
                bimodal_fb = True
            elif opt_early_coll and cand_early_coll:
                return self._emergency_stop("EMERGENCY_STOP")

        # 记录可视化采样束（按权重取 top M 条）
        self._record_fan_np(traj_x, traj_y, weights, safe_mask)

        self._nominal_np = chosen_seq.astype(np.float32)
        out_v = _clamp_scalar(float(chosen_seq[0, 0]), cfg.v_min, cfg.v_max)
        out_w = _clamp_scalar(float(chosen_seq[0, 1]), -cfg.w_max, cfg.w_max)
        if not (math.isfinite(out_v) and math.isfinite(out_w)):
            return self._emergency_stop("EMERGENCY_STOP")

        self.last_status = "TRACKING_BIMODAL_GUARD" if bimodal_fb else "TRACKING"
        self.last_trajectory = opt_traj
        self.last_min_clearance = opt_min_clr
        self.last_best_cost = min_cost
        self.last_bimodal_fallback = bimodal_fb
        return (out_v, out_w)

    def _record_fan_np(
        self,
        traj_x: np.ndarray,
        traj_y: np.ndarray,
        weights: np.ndarray,
        safe_mask: np.ndarray,
    ) -> None:
        """抽取代表性采样束（高权重 + 均匀探索样本）用于离线 HTML 可视化。"""
        m = self.cfg.record_fan_count
        if m <= 0:
            self.last_rollouts = []
            return
        k_n = traj_x.shape[0]
        top_n = min(k_n, max(1, m // 2))
        order = np.argsort(-weights)
        chosen: list[int] = list(order[:top_n].tolist())
        if len(chosen) < min(m, k_n):
            stride = max(1, k_n // max(1, m - len(chosen)))
            for idx in range(0, k_n, stride):
                if idx not in chosen:
                    chosen.append(idx)
                if len(chosen) >= min(m, k_n):
                    break
        w_max = max(float(np.max(weights)), 1e-8)
        fan: list[dict[str, Any]] = []
        step_sub = max(1, traj_x.shape[1] // 10)
        for idx in chosen:
            pts = [[round(float(traj_x[idx, t]), 3), round(float(traj_y[idx, t]), 3)] for t in range(0, traj_x.shape[1], step_sub)]
            last_pt = [round(float(traj_x[idx, -1]), 3), round(float(traj_y[idx, -1]), 3)]
            if pts[-1] != last_pt:
                pts.append(last_pt)
            fan.append({
                "w": round(float(weights[idx] / w_max), 3),
                "safe": bool(safe_mask[idx]),
                "pts": pts,
            })
        self.last_rollouts = fan

    def step_batch_torch(
        self,
        poses: Any,
        vels: Any,
        targets: Any,
        paths: Any | None = None,
        *,
        static_circles: Any | None = None,
        static_boxes: Any | None = None,
        dynamic_circles: Any | None = None,
        costmap_grid: Any | None = None,
        costmap_meta: tuple[float, float, float, float, float] | None = None,
        v_refs: Any | None = None,
        nominal_u: Any | None = None,
        num_samples: int | None = None,
        external_noise: Any | None = None,
        return_rollouts: bool = False,
    ) -> dict[str, Any]:
        """PyTorch 全向量化批量多环境 MPPI 求解（同时支持单环境 B=1 与大规模 B×K 压测）。

        张量形状约定：
        - poses: [B, 3] (x, y, yaw)
        - vels: [B, 2] (v, w)
        - targets: [B, 2] (tx, ty)
        - paths: 可选 [B, P, 2]
        - static_circles: 可选 [C, 3] (x, y, r)
        - static_boxes: 可选 [M, 4] (x0, x1, y0, y1)
        - dynamic_circles: 可选 [B, D, 5] 或 [D, 5] (x, y, r, vx, vy)
        - costmap_meta: 可选 (origin_x, origin_y, resolution, lethal_cost, soft_cost_scale)
        """
        if self.backend not in ("cuda", "torch_cpu"):
            raise RuntimeError("step_batch_torch 仅在 PyTorch 后端（torch/cuda）可用。")

        with torch.inference_mode():
            return self._step_batch_torch_impl(
                poses, vels, targets, paths,
                static_circles=static_circles,
                static_boxes=static_boxes,
                dynamic_circles=dynamic_circles,
                costmap_grid=costmap_grid,
                costmap_meta=costmap_meta,
                v_refs=v_refs,
                nominal_u=nominal_u,
                num_samples=num_samples,
                external_noise=external_noise,
                return_rollouts=return_rollouts,
            )

    def _step_batch_torch_impl(
        self,
        poses: Any,
        vels: Any,
        targets: Any,
        paths: Any | None = None,
        *,
        static_circles: Any | None = None,
        static_boxes: Any | None = None,
        dynamic_circles: Any | None = None,
        costmap_grid: Any | None = None,
        costmap_meta: tuple[float, float, float, float, float] | None = None,
        v_refs: Any | None = None,
        nominal_u: Any | None = None,
        num_samples: int | None = None,
        external_noise: Any | None = None,
        return_rollouts: bool = False,
    ) -> dict[str, Any]:
        """PyTorch 全向量化批量多环境 MPPI 核心实现（已在 inference_mode 内运行）。"""
        cfg = self.cfg
        dev = self.device
        dt_type = self._dtype
        b_n = int(poses.shape[0])
        k_n = int(cfg.num_samples if num_samples is None else num_samples)
        t_n = int(cfg.horizon_steps)

        poses_t = poses.to(device=dev, dtype=dt_type)
        vels_t = vels.to(device=dev, dtype=dt_type)
        targets_t = targets.to(device=dev, dtype=dt_type)
        if v_refs is None:
            v_refs_t = torch.full((b_n,), cfg.v_max, device=dev, dtype=dt_type)
        else:
            v_refs_t = v_refs.to(device=dev, dtype=dt_type)

        # 热启动名义序列 [B, T, 2]
        if nominal_u is None:
            nom = torch.zeros((b_n, t_n, 2), device=dev, dtype=dt_type)
        else:
            nom_in = nominal_u.to(device=dev, dtype=dt_type)
            if t_n > 1:
                nom = torch.cat([nom_in[:, 1:, :], nom_in[:, -1:, :] * 0.5], dim=1)
            else:
                nom = nom_in.clone()

        if external_noise is not None:
            noise = external_noise.to(device=dev, dtype=dt_type)
            k_n = int(noise.shape[1])
        else:
            noise = _build_correlated_noise_torch(
                self._torch_gen, (b_n, k_n, t_n), cfg.sigma_v, cfg.sigma_w, cfg.noise_corr, dev, dt_type
            )
            if k_n >= 4:
                noise[:, 0, :, :] = 0.0

        u_raw = nom[:, None, :, :] + noise  # [B, K, T, 2]
        if external_noise is None and k_n >= 16 and self._anchors_torch is not None:
            n_anc = int(self._anchors_torch.shape[0])
            u_raw[:, 1 : 1 + n_anc, :, :] = self._anchors_torch.unsqueeze(0)

        xs = poses_t[:, 0:1].expand(b_n, k_n).clone()
        ys = poses_t[:, 1:2].expand(b_n, k_n).clone()
        yaws = poses_t[:, 2:3].expand(b_n, k_n).clone()
        prev_v = vels_t[:, 0:1].clamp(cfg.v_min, cfg.v_max).expand(b_n, k_n).clone()
        prev_w = vels_t[:, 1:2].clamp(-cfg.w_max, cfg.w_max).expand(b_n, k_n).clone()
        tx = targets_t[:, 0:1]
        ty = targets_t[:, 1:2]
        v_ref = v_refs_t[:, None]

        # 预处理障碍张量
        sc_t = None
        if static_circles is not None and len(static_circles) > 0:
            sc_t = static_circles.to(device=dev, dtype=dt_type)  # [C, 3]
        bx_t = None
        if static_boxes is not None and len(static_boxes) > 0:
            bx_t = static_boxes.to(device=dev, dtype=dt_type)  # [M, 4]
        dy_t = None
        if dynamic_circles is not None and dynamic_circles.numel() > 0:
            dy_raw = dynamic_circles.to(device=dev, dtype=dt_type)
            dy_t = dy_raw.unsqueeze(0) if dy_raw.ndim == 2 else dy_raw  # [1 or B, D, 5]
        paths_t = paths.to(device=dev, dtype=dt_type) if paths is not None else None

        cm_h = cm_w = 0
        if costmap_grid is not None and costmap_meta is not None:
            cm_h, cm_w = int(costmap_grid.shape[0]), int(costmap_grid.shape[1])
            cm_ox, cm_oy, cm_res, cm_lethal, cm_soft = costmap_meta

        u_clipped_steps: list[Any] = []
        roll_x_list: list[Any] | None = [xs] if return_rollouts else None
        roll_y_list: list[Any] | None = [ys] if return_rollouts else None

        costs = torch.zeros((b_n, k_n), device=dev, dtype=dt_type)
        collided = torch.zeros((b_n, k_n), device=dev, dtype=torch.bool)
        min_clr_all = torch.full((b_n, k_n), float("inf"), device=dev, dtype=dt_type)

        dv_dn = cfg.max_decel_v * cfg.dt
        dv_up = cfg.max_accel_v * cfg.dt
        dw_lim = cfg.max_accel_w * cfg.dt
        dt_f = cfg.sim_dt
        inv_v_max = 1.0 / max(cfg.v_max, 1e-6)
        inv_w_max = 1.0 / max(cfg.w_max, 1e-6)
        inv_sig2_v = (1.0 / max(cfg.sigma_v ** 2, 1e-6)) if cfg.sigma_v > 1e-6 else 0.0
        inv_sig2_w = (1.0 / max(cfg.sigma_w ** 2, 1e-6)) if cfg.sigma_w > 1e-6 else 0.0
        band_lim = cfg.safety_margin + cfg.clearance_band

        for step in range(t_n):
            v_lo = torch.clamp(prev_v - dv_dn, min=cfg.v_min)
            v_hi = torch.clamp(prev_v + dv_up, max=cfg.v_max)
            vt = torch.max(torch.min(u_raw[:, :, step, 0], v_hi), v_lo)

            w_lo = torch.clamp(prev_w - dw_lim, min=-cfg.w_max)
            w_hi = torch.clamp(prev_w + dw_lim, max=cfg.w_max)
            wt = torch.max(torch.min(u_raw[:, :, step, 1], w_hi), w_lo)
            u_clipped_steps.append(torch.stack([vt, wt], dim=-1))

            # 精确圆弧积分（全 GPU 向量化无分支）
            abs_w = torch.abs(wt)
            small = abs_w < 1e-5
            safe_w = torch.where(small, torch.ones_like(wt), wt)
            nyaw = yaws + wt * dt_f
            arc_r = vt / safe_w
            dx_lin = vt * torch.cos(yaws) * dt_f
            dy_lin = vt * torch.sin(yaws) * dt_f
            dx_arc = arc_r * (torch.sin(nyaw) - torch.sin(yaws))
            dy_arc = arc_r * (torch.cos(yaws) - torch.cos(nyaw))
            xs = xs + torch.where(small, dx_lin, dx_arc)
            ys = ys + torch.where(small, dy_lin, dy_arc)
            yaws = torch.atan2(torch.sin(nyaw), torch.cos(nyaw))

            if roll_x_list is not None and roll_y_list is not None:
                roll_x_list.append(xs)
                roll_y_list.append(ys)

            sim_t = (step + 1) * dt_f
            step_boost = 1.0 + cfg.early_collision_boost * (1.0 - step / max(1, t_n))

            clr = torch.full((b_n, k_n), float("inf"), device=dev, dtype=dt_type)
            step_hit = torch.zeros((b_n, k_n), device=dev, dtype=torch.bool)

            if sc_t is not None:
                dx_c = xs.unsqueeze(-1) - sc_t[:, 0]
                dy_c = ys.unsqueeze(-1) - sc_t[:, 1]
                d_sc = torch.sqrt(dx_c * dx_c + dy_c * dy_c + 1e-12) - sc_t[:, 2] - cfg.robot_radius
                c_sc = d_sc.min(dim=-1).values
                clr = torch.minimum(clr, c_sc)
                step_hit = step_hit | (c_sc <= cfg.safety_margin)

            if bx_t is not None:
                dx_b = torch.clamp(torch.maximum(bx_t[:, 0] - xs.unsqueeze(-1), xs.unsqueeze(-1) - bx_t[:, 1]), min=0.0)
                dy_b = torch.clamp(torch.maximum(bx_t[:, 2] - ys.unsqueeze(-1), ys.unsqueeze(-1) - bx_t[:, 3]), min=0.0)
                d_bx = torch.sqrt(dx_b * dx_b + dy_b * dy_b + 1e-12) - cfg.robot_radius
                c_bx = d_bx.min(dim=-1).values
                clr = torch.minimum(clr, c_bx)
                step_hit = step_hit | (c_bx <= cfg.safety_margin)

            if dy_t is not None:
                px_d = dy_t[:, :, 0] + dy_t[:, :, 3] * sim_t  # [1|B, D]
                py_d = dy_t[:, :, 1] + dy_t[:, :, 4] * sim_t
                rad_d = dy_t[:, :, 2]
                dx_d = xs.unsqueeze(-1) - px_d.unsqueeze(1)
                dy_d = ys.unsqueeze(-1) - py_d.unsqueeze(1)
                d_dy = torch.sqrt(dx_d * dx_d + dy_d * dy_d + 1e-12) - rad_d.unsqueeze(1) - cfg.robot_radius
                c_dy = d_dy.min(dim=-1).values
                dyn_margin = cfg.safety_margin + cfg.dynamic_margin_growth * sim_t
                clr = torch.minimum(clr, c_dy)
                step_hit = step_hit | (c_dy <= dyn_margin)

            min_clr_all = torch.minimum(min_clr_all, clr)

            if costmap_grid is not None and cm_h > 0 and cm_w > 0:
                ix = torch.floor((xs - cm_ox) / cm_res).to(torch.long)
                jy = torch.floor((ys - cm_oy) / cm_res).to(torch.long)
                valid = (ix >= 0) & (ix < cm_w) & (jy >= 0) & (jy < cm_h)
                vals = costmap_grid[jy.clamp(0, cm_h - 1), ix.clamp(0, cm_w - 1)]
                vals = torch.where(valid, vals, torch.full_like(vals, cm_lethal))
                step_hit = step_hit | (vals >= cm_lethal)
                costs = costs + cfg.weight_costmap * torch.clamp(vals / max(cm_soft, 1.0), 0.0, 1.0)

            collided = collided | step_hit
            costs = costs + torch.where(step_hit, torch.full_like(costs, cfg.collision_penalty * step_boost), torch.zeros_like(costs))
            in_band = torch.isfinite(clr) & (clr < band_lim)
            excess = torch.clamp(clr - cfg.safety_margin, min=0.0)
            rep = torch.exp(-cfg.clearance_decay * excess)
            costs = costs + torch.where(in_band, cfg.weight_clearance * rep, torch.zeros_like(costs))

            d_goal = torch.sqrt((xs - tx) ** 2 + (ys - ty) ** 2 + 1e-12)
            costs = costs + cfg.weight_goal * d_goal
            if paths_t is not None:
                px_p = paths_t[:, :, 0].unsqueeze(1)
                py_p = paths_t[:, :, 1].unsqueeze(1)
                d_p = torch.sqrt((xs.unsqueeze(-1) - px_p) ** 2 + (ys.unsqueeze(-1) - py_p) ** 2 + 1e-12).min(dim=-1).values
                costs = costs + cfg.weight_path * d_p

            costs = costs + cfg.weight_speed * ((vt - v_ref) * inv_v_max) ** 2
            costs = costs + cfg.weight_smooth_v * ((vt - prev_v) * inv_v_max) ** 2
            costs = costs + cfg.weight_smooth_w * ((wt - prev_w) * inv_w_max) ** 2
            costs = costs + cfg.weight_ang_vel * (wt * inv_w_max) ** 2

            if cfg.weight_action_reg > 0.0:
                nv_s = nom[:, step:step + 1, 0]
                nw_s = nom[:, step:step + 1, 1]
                reg = nv_s * (vt - nv_s) * inv_sig2_v + nw_s * (wt - nw_s) * inv_sig2_w
                costs = costs + (cfg.weight_action_reg * cfg.lambda_temp) * reg

            prev_v = vt
            prev_w = wt

        end_d = torch.sqrt((xs - tx) ** 2 + (ys - ty) ** 2 + 1e-12)
        t_ang = torch.atan2(ty - ys, tx - xs)
        yaw_err = torch.abs(torch.atan2(torch.sin(t_ang - yaws), torch.cos(t_ang - yaws))) / math.pi
        costs = costs + cfg.weight_terminal_goal * end_d + cfg.weight_terminal_yaw * yaw_err

        u_all = torch.stack(u_clipped_steps, dim=2)  # [B, K, T, 2]
        safe_mask = ~collided
        has_safe = safe_mask.any(dim=-1, keepdim=True)
        score_for_w = torch.where(has_safe & (~safe_mask), torch.full_like(costs, 1e9), costs)
        min_cost = score_for_w.min(dim=-1, keepdim=True).values
        shifted = torch.clamp((score_for_w - min_cost) / cfg.lambda_temp, 0.0, 60.0)
        exp_w = torch.where(score_for_w < 5e8, torch.exp(-shifted), torch.zeros_like(costs))
        w_sum = exp_w.sum(dim=-1, keepdim=True)
        fallback_best = torch.zeros_like(costs)
        best_indices = score_for_w.argmin(dim=-1)
        fallback_best.scatter_(1, best_indices.unsqueeze(1), 1.0)
        weights = torch.where(w_sum > 1e-12, exp_w / torch.clamp(w_sum, min=1e-12), fallback_best)

        u_star = torch.einsum("bk,bktd->btd", weights, u_all)  # [B, T, 2]
        cmd = u_star[:, 0, :]

        out: dict[str, Any] = {
            "cmd": cmd,
            "nominal_u": u_star,
            "costs": costs,
            "weights": weights,
            "safe_mask": safe_mask,
            "min_clearance": min_clr_all,
            "best_indices": best_indices,
            "u_all": u_all,
        }
        if return_rollouts and roll_x_list is not None and roll_y_list is not None:
            out["traj_x"] = torch.stack(roll_x_list, dim=-1)  # [B, K, T+1]
            out["traj_y"] = torch.stack(roll_y_list, dim=-1)
        return out

    def _compute_torch_single(
        self,
        pose: tuple[float, float, float],
        vel: tuple[float, float],
        target: tuple[float, float],
        subpath: list[tuple[float, float]],
        v_ref: float,
        parsed: ParsedObstacles,
        costmap: Costmap2D | None,
        cm_np: np.ndarray | None,
        cm_torch: Any,
        *,
        external_noise: Any | None = None,
    ) -> tuple[float, float]:
        """利用 PyTorch GPU/CPU 向量化执行单环境 MPPI，并做双峰防撞与急停校验。"""
        cfg = self.cfg
        dev = self.device
        dt_type = self._dtype
        poses_t = torch.tensor([pose], device=dev, dtype=dt_type)
        vels_t = torch.tensor([vel], device=dev, dtype=dt_type)
        targets_t = torch.tensor([target], device=dev, dtype=dt_type)
        paths_t = torch.tensor([subpath], device=dev, dtype=dt_type)
        v_refs_t = torch.tensor([v_ref], device=dev, dtype=dt_type)

        # 点障碍按极小圆处理（r=0），统一走静态圆张量核（并按内容缓存避免重复 H2D 传输）
        sc_list = tuple(parsed.static_circles) + tuple((px, py, 0.0) for px, py in parsed.points)
        if sc_list:
            if self._cached_sc_key != sc_list:
                self._cached_sc_key = sc_list
                self._cached_sc_torch = torch.tensor(sc_list, device=dev, dtype=dt_type)
            sc_t = self._cached_sc_torch
        else:
            sc_t = None
        bx_list = tuple(parsed.boxes)
        if bx_list:
            if self._cached_bx_key != bx_list:
                self._cached_bx_key = bx_list
                self._cached_bx_torch = torch.tensor(bx_list, device=dev, dtype=dt_type)
            bx_t = self._cached_bx_torch
        else:
            bx_t = None
        dy_t = torch.tensor(parsed.dynamic_circles, device=dev, dtype=dt_type) if parsed.dynamic_circles else None

        cm_meta = None
        if costmap is not None and cm_torch is not None:
            cm_meta = (
                costmap.origin_x,
                costmap.origin_y,
                costmap.resolution,
                costmap.lethal_cost,
                max(costmap.soft_cost_scale, 1.0),
            )

        res = self.step_batch_torch(
            poses=poses_t,
            vels=vels_t,
            targets=targets_t,
            paths=paths_t,
            static_circles=sc_t,
            static_boxes=bx_t,
            dynamic_circles=dy_t,
            costmap_grid=cm_torch,
            costmap_meta=cm_meta,
            v_refs=v_refs_t,
            nominal_u=self._nominal_torch,
            external_noise=external_noise,
            return_rollouts=(cfg.record_fan_count > 0),
        )

        u_star_np = res["nominal_u"][0].detach().cpu().numpy()
        weights_np = res["weights"][0].detach().cpu().numpy()
        safe_np = res["safe_mask"][0].detach().cpu().numpy()
        costs_np = res["costs"][0].detach().cpu().numpy()
        best_idx = int(res["best_indices"][0].item())
        feasible_count = int(np.sum(safe_np))
        k_n = int(weights_np.shape[0])
        self.last_feasible_ratio = feasible_count / max(1, k_n)
        self.last_num_samples = k_n

        # 严格钳位加权最优序列（保证满足动力学硬约束）
        u_clipped = np.empty_like(u_star_np)
        pv, pw = _clamp_scalar(vel[0], cfg.v_min, cfg.v_max), _clamp_scalar(vel[1], -cfg.w_max, cfg.w_max)
        for step in range(u_star_np.shape[0]):
            nv = _clamp_scalar(float(u_star_np[step, 0]), max(cfg.v_min, pv - cfg.max_decel_v * cfg.dt), min(cfg.v_max, pv + cfg.max_accel_v * cfg.dt))
            nw = _clamp_scalar(float(u_star_np[step, 1]), max(-cfg.w_max, pw - cfg.max_accel_w * cfg.dt), min(cfg.w_max, pw + cfg.max_accel_w * cfg.dt))
            u_clipped[step, 0] = nv
            u_clipped[step, 1] = nw
            pv, pw = nv, nw

        opt_traj, opt_early_coll, opt_any_coll, opt_min_clr = self._rollout_single_seq_np(pose, u_clipped, parsed, costmap, cm_np)
        bimodal_fb = False
        chosen_seq = u_clipped
        if opt_any_coll:
            cand_seq = res["u_all"][0, best_idx].detach().cpu().numpy()
            cand_traj, cand_early_coll, cand_any_coll, cand_min_clr = self._rollout_single_seq_np(pose, cand_seq, parsed, costmap, cm_np)
            if feasible_count > 0 and not cand_any_coll:
                chosen_seq = cand_seq
                opt_traj = cand_traj
                opt_min_clr = cand_min_clr
                bimodal_fb = True
            elif not cand_early_coll and cand_min_clr > opt_min_clr:
                chosen_seq = cand_seq
                opt_traj = cand_traj
                opt_min_clr = cand_min_clr
                bimodal_fb = True
            elif opt_early_coll and cand_early_coll:
                return self._emergency_stop("EMERGENCY_STOP")

        if cfg.record_fan_count > 0 and "traj_x" in res:
            self._record_fan_np(
                res["traj_x"][0].detach().cpu().numpy(),
                res["traj_y"][0].detach().cpu().numpy(),
                weights_np,
                safe_np,
            )
        else:
            self.last_rollouts = []

        self._nominal_torch = torch.from_numpy(chosen_seq.astype(np.float32)).unsqueeze(0).to(device=dev, dtype=dt_type)
        out_v = _clamp_scalar(float(chosen_seq[0, 0]), cfg.v_min, cfg.v_max)
        out_w = _clamp_scalar(float(chosen_seq[0, 1]), -cfg.w_max, cfg.w_max)
        if not (math.isfinite(out_v) and math.isfinite(out_w)):
            return self._emergency_stop("EMERGENCY_STOP")

        self.last_status = "TRACKING_BIMODAL_GUARD" if bimodal_fb else "TRACKING"
        self.last_trajectory = opt_traj
        self.last_min_clearance = opt_min_clr
        self.last_best_cost = float(costs_np[best_idx])
        self.last_bimodal_fallback = bimodal_fb
        return (out_v, out_w)

    def compute_cmd(
        self,
        pose: Sequence[float] | None,
        vel: Sequence[float] | None,
        path: Sequence[Sequence[float]] | None,
        obstacles: Any = None,
        *,
        costmap: Costmap2D | None = None,
        dist_goal: float | None = None,
        external_noise: Any | None = None,
    ) -> tuple[float, float]:
        """计算当前控制周期的最佳差速轮速度指令 (v, w)。

        与 DWALocalPlanner.compute_cmd 完全接口兼容，额外支持 5 元组动态行人
        (x, y, r, vx, vy) 的因果恒速预测。
        """
        cfg = self.cfg

        # ---- 1. 输入校验 ----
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

        active_cm = costmap
        geo_obs = obstacles
        if isinstance(obstacles, Costmap2D):
            active_cm = obstacles
            geo_obs = None
        parsed = parse_obstacles_with_velocity(geo_obs)

        # ---- 2. 目标判定与减速参考速度 ----
        gx, gy = clean_path[-1]
        true_dist_goal: float | None = None
        if dist_goal is not None:
            try:
                dg = float(dist_goal)
                if math.isfinite(dg):
                    true_dist_goal = max(0.0, dg)
            except (TypeError, ValueError):
                true_dist_goal = None
        if true_dist_goal is None:
            true_dist_goal = math.hypot(gx - x, gy - y)

        if true_dist_goal <= cfg.goal_tolerance:
            return self._emergency_stop("GOAL_REACHED")

        target, subpath = _select_lookahead_and_subpath(x, y, clean_path, cfg.lookahead_dist)
        init_heading_err = abs(_wrap_angle_scalar(math.atan2(target[1] - y, target[0] - x) - yaw))
        if true_dist_goal < cfg.slow_down_dist:
            v_ref = min(cfg.v_max, max(0.0, cfg.approach_gain * true_dist_goal))
        else:
            v_ref = cfg.v_max
        if init_heading_err > math.pi * 0.45:
            v_ref = v_ref * max(0.0, math.cos(init_heading_err))

        cm_np, cm_torch = self._get_costmap_cache(active_cm)
        pose_tuple = (x, y, yaw)
        vel_tuple = (v_cur, w_cur)

        if self.backend in ("cuda", "torch_cpu"):
            return self._compute_torch_single(
                pose_tuple, vel_tuple, target, subpath, v_ref, parsed, active_cm, cm_np, cm_torch,
                external_noise=external_noise,
            )
        return self._compute_numpy_single(
            pose_tuple, vel_tuple, target, subpath, v_ref, parsed, active_cm, cm_np,
            external_noise=external_noise,
        )
