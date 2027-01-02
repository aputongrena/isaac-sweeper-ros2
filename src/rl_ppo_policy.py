"""v4 PPO 动态避障强化学习策略纯 NumPy 推理模块（零 PyTorch 依赖）。

设计目标：
1. 与仓库现有 DWA / MPPI 保持完全一致的调用签名与安全契约：
   `compute_cmd(pose, vel, path, obstacles=None, costmap=None) -> (v, w)`；
2. 零重依赖：仅依赖 Python 标准库与 NumPy，保证无 PyTorch 的离线 CI 100% 可跑；
3. 单一真值：导出观测维度、激光射线角度、前瞻距离与运动学边界常量，
   供 GPU 训练环境（`src/rl_ppo_env.py`）直接复用，确保训练与推理数值严格一致；
4. 安全兜底：严格执行 `v_min=0.0`、`v_max=0.70`、`w_max=1.10` 与加减速度限幅，
   遇到 NaN / Inf / 空路径 / 非法位姿时安全急停，绝不输出非法指令。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
from typing import Any, Sequence

import numpy as np

# 与 benchmark_mppi_v3.py / DWAConfig / MPPIConfig 严格对齐的物理边界常量
V_MIN = 0.0
V_MAX = 0.70
W_MAX = 1.10
MAX_ACCEL_V = 1.00
MAX_DECEL_V = 1.50
MAX_ACCEL_W = 2.20
DT = 0.10
ROBOT_RADIUS = 0.17
GOAL_TOL = 0.28

# 因果观测规范（单一真值，与 rl_ppo_env.py 共享）
N_RAYS = 36
MAX_LIDAR_RANGE = 3.50
LOOKAHEAD_NEAR = 0.85
LOOKAHEAD_FAR = 1.65
K_NEAREST_PEDS = 3
PED_SENSOR_RANGE = 4.50
PED_VEL_SCALE = 1.00
PED_RADIUS_SCALE = 0.50
NEAR_DIST_SCALE = 3.00
GOAL_DIST_SCALE = 6.00
POINT_OBS_RADIUS = 0.05

# 观测向量总长度：36 + 3 + 2 + 3 + 3*6 + 2 = 64
OBS_DIM = N_RAYS + 3 + 2 + 3 + K_NEAREST_PEDS * 6 + 2
ACTION_DIM = 2

# 固定 360° 均匀激光射线角（车体坐标系 [-pi, pi)）
RAY_ANGLES_NP: np.ndarray = np.linspace(
    -math.pi,
    math.pi,
    N_RAYS,
    endpoint=False,
    dtype=np.float32,
)
RAY_COS_NP: np.ndarray = np.cos(RAY_ANGLES_NP).astype(np.float32)
RAY_SIN_NP: np.ndarray = np.sin(RAY_ANGLES_NP).astype(np.float32)

DEFAULT_WEIGHTS_PATH = pathlib.Path(__file__).resolve().parent / "rl_ppo_weights_v4.npz"
MAX_WEIGHTS_BYTES = 500 * 1024  # 红线：提交到 Git 的推理权重必须 < 500 KB


def _wrap_angle(angle: float) -> float:
    """将角度归一化到 [-pi, pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(value: float, lo: float, hi: float) -> float:
    """将标量钳位到 [lo, hi]。"""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _is_finite_seq(seq: Any, min_len: int) -> bool:
    """检查输入序列至少包含 min_len 个合法有限实数（排除 bool 与字符串）。"""
    if seq is None or isinstance(seq, (str, bytes)):
        return False
    try:
        if len(seq) < min_len:
            return False
        for k in range(min_len):
            val = seq[k]
            if isinstance(val, bool) or not math.isfinite(float(val)):
                return False
    except (TypeError, ValueError):
        return False
    return True


@dataclass(frozen=True)
class PPOPolicyConfig:
    """纯 NumPy PPO 推理配置参数（默认对齐 benchmark_mppi_v3.py 运动学）。"""

    v_min: float = V_MIN
    v_max: float = V_MAX
    w_max: float = W_MAX
    max_accel_v: float = MAX_ACCEL_V
    max_decel_v: float = MAX_DECEL_V
    max_accel_w: float = MAX_ACCEL_W
    dt: float = DT
    robot_radius: float = ROBOT_RADIUS
    goal_tolerance: float = GOAL_TOL
    max_lidar_range: float = MAX_LIDAR_RANGE
    lookahead_near: float = LOOKAHEAD_NEAR
    lookahead_far: float = LOOKAHEAD_FAR
    ped_sensor_range: float = PED_SENSOR_RANGE
    apply_accel_limit: bool = True
    rollout_steps: int = 12


def _validate_policy_config(cfg: PPOPolicyConfig) -> None:
    """校验策略配置数值合法性。"""
    nums = (
        cfg.v_min,
        cfg.v_max,
        cfg.w_max,
        cfg.max_accel_v,
        cfg.max_decel_v,
        cfg.max_accel_w,
        cfg.dt,
        cfg.robot_radius,
        cfg.goal_tolerance,
        cfg.max_lidar_range,
        cfg.lookahead_near,
        cfg.lookahead_far,
        cfg.ped_sensor_range,
    )
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in nums):
        raise ValueError("PPOPolicyConfig 数值参数必须为有限实数")
    if cfg.v_max <= 0.0 or cfg.v_min > cfg.v_max:
        raise ValueError("PPOPolicyConfig 线速度范围非法")
    if cfg.w_max <= 0.0:
        raise ValueError("PPOPolicyConfig.w_max 必须大于 0")
    if cfg.max_accel_v <= 0.0 or cfg.max_decel_v <= 0.0 or cfg.max_accel_w <= 0.0:
        raise ValueError("PPOPolicyConfig 加减速度上限必须大于 0")
    if cfg.dt <= 0.0 or cfg.robot_radius < 0.0 or cfg.goal_tolerance < 0.0:
        raise ValueError("PPOPolicyConfig 时间步长、半径或容差非法")
    if cfg.max_lidar_range <= 0.0 or cfg.ped_sensor_range <= 0.0:
        raise ValueError("PPOPolicyConfig 传感器量程必须大于 0")
    if cfg.lookahead_near <= 0.0 or cfg.lookahead_far < cfg.lookahead_near:
        raise ValueError("PPOPolicyConfig 前瞻距离必须满足 0 < near <= far")


def _parse_obstacles_np(
    obstacles: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """将混合障碍列表解析为静态 AABB 数组 [M_b, 4] 与圆障碍数组 [M_c, 5]。

    静态点 (x, y) 转为小圆 (x, y, POINT_OBS_RADIUS, 0, 0)；
    静态圆 (x, y, r) 转为 (x, y, r, 0, 0)；
    动态圆 (x, y, r, vx, vy) 保留瞬时速度供行人观测通道消费。
    """
    boxes: list[tuple[float, float, float, float]] = []
    circles: list[tuple[float, float, float, float, float, float]] = []  # 最后一列 1.0 表示动态行人

    if obstacles is None or isinstance(obstacles, (str, bytes)):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 6), dtype=np.float32)
    try:
        iterator = iter(obstacles)
    except TypeError:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 6), dtype=np.float32)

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
                    circles.append((ox, oy, POINT_OBS_RADIUS, 0.0, 0.0, 0.0))
            elif n == 3:
                ox, oy, rad = float(item[0]), float(item[1]), float(item[2])
                if math.isfinite(ox) and math.isfinite(oy) and math.isfinite(rad):
                    circles.append((ox, oy, max(0.0, rad), 0.0, 0.0, 0.0))
            elif n == 4:
                x0, x1, y0, y1 = (float(item[k]) for k in range(4))
                if all(math.isfinite(v) for v in (x0, x1, y0, y1)):
                    boxes.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
            elif n == 5:
                ox, oy, rad, vx, vy = (float(item[k]) for k in range(5))
                if all(math.isfinite(v) for v in (ox, oy, rad, vx, vy)):
                    circles.append((ox, oy, max(0.0, rad), vx, vy, 1.0))
        except (TypeError, ValueError):
            continue

    box_arr = np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
    cir_arr = np.asarray(circles, dtype=np.float32) if circles else np.zeros((0, 6), dtype=np.float32)
    return box_arr, cir_arr


def _compute_lidar_np(
    x: float,
    y: float,
    yaw: float,
    boxes: np.ndarray,
    circles: np.ndarray,
    max_range: float,
) -> np.ndarray:
    """用解析式射线求交计算车体 360° 36 线激光距离 [N_RAYS]（与 GPU 版公式完全一致）。"""
    c_y = math.cos(yaw)
    s_y = math.sin(yaw)
    dx = (c_y * RAY_COS_NP - s_y * RAY_SIN_NP).astype(np.float32)
    dy = (s_y * RAY_COS_NP + c_y * RAY_SIN_NP).astype(np.float32)
    best = np.full(N_RAYS, float(max_range), dtype=np.float32)

    # 1) 射线与 AABB 盒求交（slab 法）
    if boxes.shape[0] > 0:
        eps = np.float32(1e-7)
        inv_dx = np.where(np.abs(dx) > eps, np.float32(1.0) / np.where(np.abs(dx) > eps, dx, np.float32(1.0)), np.float32(1e9))
        inv_dy = np.where(np.abs(dy) > eps, np.float32(1.0) / np.where(np.abs(dy) > eps, dy, np.float32(1.0)), np.float32(1e9))

        x0 = boxes[None, :, 0] - np.float32(x)
        x1 = boxes[None, :, 1] - np.float32(x)
        y0 = boxes[None, :, 2] - np.float32(y)
        y1 = boxes[None, :, 3] - np.float32(y)

        # 平行轴向分量单独处理，防止大数误差
        parallel_x = (np.abs(dx) <= eps)[:, None]
        inside_x = (x0 <= 0.0) & (x1 >= 0.0)
        tx1 = x0 * inv_dx[:, None]
        tx2 = x1 * inv_dx[:, None]
        txmin = np.where(parallel_x, np.where(inside_x, np.float32(-1e9), np.float32(1e9)), np.minimum(tx1, tx2))
        txmax = np.where(parallel_x, np.where(inside_x, np.float32(1e9), np.float32(-1e9)), np.maximum(tx1, tx2))

        parallel_y = (np.abs(dy) <= eps)[:, None]
        inside_y = (y0 <= 0.0) & (y1 >= 0.0)
        ty1 = y0 * inv_dy[:, None]
        ty2 = y1 * inv_dy[:, None]
        tymin = np.where(parallel_y, np.where(inside_y, np.float32(-1e9), np.float32(1e9)), np.minimum(ty1, ty2))
        tymax = np.where(parallel_y, np.where(inside_y, np.float32(1e9), np.float32(-1e9)), np.maximum(ty1, ty2))

        t_enter = np.maximum(txmin, tymin)
        t_exit = np.minimum(txmax, tymax)
        hit = (t_exit >= 0.0) & (t_enter <= t_exit)
        t_hit = np.where(t_enter >= 0.0, t_enter, np.float32(0.0))
        t_hit = np.where(hit, t_hit, np.float32(max_range))
        best = np.minimum(best, np.min(t_hit, axis=1))

    # 2) 射线与圆障碍求交（单位方向向量下简化二次方程）
    if circles.shape[0] > 0:
        cx = circles[None, :, 0] - np.float32(x)
        cy = circles[None, :, 1] - np.float32(y)
        cr = circles[None, :, 2]
        # 射线起点到圆心向量 oc = (-cx, -cy)，proj = c · d
        proj = cx * dx[:, None] + cy * dy[:, None]
        c_sq = cx * cx + cy * cy
        r_sq = cr * cr
        perp_sq = c_sq - proj * proj
        inside = c_sq <= r_sq
        disc = r_sq - perp_sq
        valid = (disc >= 0.0) & ((proj >= 0.0) | inside)
        t_cir = np.where(inside, np.float32(0.0), proj - np.sqrt(np.maximum(disc, np.float32(0.0))))
        t_cir = np.where(valid & (t_cir >= 0.0), t_cir, np.float32(max_range))
        best = np.minimum(best, np.min(t_cir, axis=1))

    return np.clip(best, np.float32(0.0), np.float32(max_range))


def _select_path_targets(
    x: float,
    y: float,
    path: Sequence[tuple[float, float]],
    near_dist: float,
    far_dist: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """从参考折线选取近前瞻点、远前瞻点与终点（保持局部路径跟踪泛化性）。"""
    best_idx = 0
    best_d2 = math.inf
    for idx, (px, py) in enumerate(path):
        d2 = (px - x) ** 2 + (py - y) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_idx = idx

    n = len(path)
    near_idx = n - 1
    far_idx = n - 1
    found_near = False
    for idx in range(best_idx, n):
        d = math.hypot(path[idx][0] - x, path[idx][1] - y)
        if not found_near and d >= near_dist:
            near_idx = idx
            found_near = True
        if d >= far_dist:
            far_idx = idx
            break
    return path[near_idx], path[far_idx], path[-1]


def _min_clearance_from_parsed(
    x: float,
    y: float,
    boxes: np.ndarray,
    circles: np.ndarray,
    robot_radius: float,
) -> float:
    """计算机器人外接圆到所有解析障碍物的最小表面净距。"""
    best = math.inf
    if boxes.shape[0] > 0:
        dx = np.maximum(np.maximum(boxes[:, 0] - x, 0.0), x - boxes[:, 1])
        dy = np.maximum(np.maximum(boxes[:, 2] - y, 0.0), y - boxes[:, 3])
        best = min(best, float(np.min(np.hypot(dx, dy))) - robot_radius)
    if circles.shape[0] > 0:
        d = np.hypot(circles[:, 0] - x, circles[:, 1] - y) - circles[:, 2] - robot_radius
        best = min(best, float(np.min(d)))
    return best


def build_observation_np(
    pose: tuple[float, float, float],
    vel: tuple[float, float],
    path: Sequence[tuple[float, float]],
    obstacles: Any = None,
    cfg: PPOPolicyConfig | None = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """构建 64 维因果观测向量，返回 (obs, min_clearance, boxes, circles)。"""
    eff_cfg = cfg if cfg is not None else PPOPolicyConfig()
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    cur_v, cur_w = float(vel[0]), float(vel[1])
    boxes, circles = _parse_obstacles_np(obstacles)
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    # 1) 36 线 360° 归一化激光距离（静态 + 动态瞬时快照）
    lidar = _compute_lidar_np(x, y, yaw, boxes, circles, eff_cfg.max_lidar_range)
    obs[:N_RAYS] = lidar / np.float32(eff_cfg.max_lidar_range)

    # 2) 近前瞻点、远前瞻点与终点（车体相对位姿）
    near_pt, far_pt, goal_pt = _select_path_targets(
        x, y, path, eff_cfg.lookahead_near, eff_cfg.lookahead_far
    )
    dx_n, dy_n = near_pt[0] - x, near_pt[1] - y
    dist_n = math.hypot(dx_n, dy_n)
    ang_n = _wrap_angle(math.atan2(dy_n, dx_n) - yaw)
    obs[36] = math.sin(ang_n)
    obs[37] = math.cos(ang_n)
    obs[38] = min(dist_n, NEAR_DIST_SCALE) / NEAR_DIST_SCALE

    dx_f, dy_f = far_pt[0] - x, far_pt[1] - y
    ang_f = _wrap_angle(math.atan2(dy_f, dx_f) - yaw)
    obs[39] = math.sin(ang_f)
    obs[40] = math.cos(ang_f)

    dx_g, dy_g = goal_pt[0] - x, goal_pt[1] - y
    dist_g = math.hypot(dx_g, dy_g)
    ang_g = _wrap_angle(math.atan2(dy_g, dx_g) - yaw)
    obs[41] = math.sin(ang_g)
    obs[42] = math.cos(ang_g)
    obs[43] = min(dist_g, GOAL_DIST_SCALE) / GOAL_DIST_SCALE

    # 3) 最近 K_NEAREST_PEDS=3 个动态行人 (dx, dy, vx, vy, r, closeness)（严格车体坐标系瞬时观测）
    if circles.shape[0] > 0:
        dyn_mask = circles[:, 5] > 0.5
        if np.any(dyn_mask):
            dyn = circles[dyn_mask]
            wx = dyn[:, 0] - np.float32(x)
            wy = dyn[:, 1] - np.float32(y)
            radii = dyn[:, 2]
            center_dist = np.hypot(wx, wy)
            surf_dist = center_dist - radii - np.float32(eff_cfg.robot_radius)
            in_range = np.nonzero(center_dist <= eff_cfg.ped_sensor_range)[0]
            if in_range.size > 0:
                order = in_range[np.argsort(surf_dist[in_range])][:K_NEAREST_PEDS]
                c_y = math.cos(yaw)
                s_y = math.sin(yaw)
                for slot, idx in enumerate(order):
                    px_r = c_y * float(wx[idx]) + s_y * float(wy[idx])
                    py_r = -s_y * float(wx[idx]) + c_y * float(wy[idx])
                    pvx_r = c_y * float(dyn[idx, 3]) + s_y * float(dyn[idx, 4])
                    pvy_r = -s_y * float(dyn[idx, 3]) + c_y * float(dyn[idx, 4])
                    rad_f = float(radii[idx])
                    s_d = float(surf_dist[idx])
                    base = 44 + slot * 6
                    obs[base + 0] = _clamp(px_r / eff_cfg.ped_sensor_range, -1.0, 1.0)
                    obs[base + 1] = _clamp(py_r / eff_cfg.ped_sensor_range, -1.0, 1.0)
                    obs[base + 2] = _clamp(pvx_r / PED_VEL_SCALE, -1.5, 1.5)
                    obs[base + 3] = _clamp(pvy_r / PED_VEL_SCALE, -1.5, 1.5)
                    obs[base + 4] = _clamp(rad_f / PED_RADIUS_SCALE, 0.0, 1.0)
                    obs[base + 5] = _clamp(1.0 - max(0.0, s_d) / eff_cfg.ped_sensor_range, 0.0, 1.0)

    # 4) 当前线速度与角速度
    obs[62] = _clamp(cur_v / eff_cfg.v_max, 0.0, 1.0)
    obs[63] = _clamp(cur_w / eff_cfg.w_max, -1.0, 1.0)

    min_clr = _min_clearance_from_parsed(x, y, boxes, circles, eff_cfg.robot_radius)
    return obs, min_clr, boxes, circles


def map_raw_action_to_cmd_np(
    raw_action: np.ndarray,
    cfg: PPOPolicyConfig,
    cur_vel: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """将 MLP 原始输出经 tanh 映射到合法差速轮速度空间并可选施加加减速约束。"""
    u_v = float(raw_action[0])
    u_w = float(raw_action[1])
    if not (math.isfinite(u_v) and math.isfinite(u_w)):
        return (0.0, 0.0)
    a_v = math.tanh(_clamp(u_v, -12.0, 12.0))
    a_w = math.tanh(_clamp(u_w, -12.0, 12.0))
    cmd_v = cfg.v_min + 0.5 * (a_v + 1.0) * (cfg.v_max - cfg.v_min)
    cmd_w = a_w * cfg.w_max
    cmd_v = _clamp(cmd_v, cfg.v_min, cfg.v_max)
    cmd_w = _clamp(cmd_w, -cfg.w_max, cfg.w_max)

    if cfg.apply_accel_limit and cur_vel is not None:
        cv = _clamp(float(cur_vel[0]), cfg.v_min, cfg.v_max)
        cw = _clamp(float(cur_vel[1]), -cfg.w_max, cfg.w_max)
        cmd_v = _clamp(cmd_v, max(cfg.v_min, cv - cfg.max_decel_v * cfg.dt), min(cfg.v_max, cv + cfg.max_accel_v * cfg.dt))
        cmd_w = _clamp(cmd_w, max(-cfg.w_max, cw - cfg.max_accel_w * cfg.dt), min(cfg.w_max, cw + cfg.max_accel_w * cfg.dt))
    return (cmd_v, cmd_w)


class RLPPOPolicy:
    """基于轻量化 `.npz` MLP 权重的纯 NumPy PPO 动态避障推理策略。"""

    def __init__(
        self,
        weights_path: str | pathlib.Path | None = None,
        config: PPOPolicyConfig | None = None,
    ) -> None:
        cfg = config if config is not None else PPOPolicyConfig()
        _validate_policy_config(cfg)
        self.cfg = cfg
        path = pathlib.Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        if not path.exists():
            raise FileNotFoundError(f"未找到 PPO 推理权重文件：{path}")
        self.weights_path = path
        self.weights_bytes = path.stat().st_size

        with np.load(path, allow_pickle=False) as data:
            self.w0 = np.asarray(data["w0"], dtype=np.float32)
            self.b0 = np.asarray(data["b0"], dtype=np.float32)
            self.w1 = np.asarray(data["w1"], dtype=np.float32)
            self.b1 = np.asarray(data["b1"], dtype=np.float32)
            self.w2 = np.asarray(data["w2"], dtype=np.float32)
            self.b2 = np.asarray(data["b2"], dtype=np.float32)
            self.obs_dim = int(data["obs_dim"]) if "obs_dim" in data else int(self.w0.shape[1])
            self.act_dim = int(data["act_dim"]) if "act_dim" in data else int(self.w2.shape[0])

        self._validate_weights()
        self.last_status: str = "IDLE"
        self.last_trajectory: list[tuple[float, float, float]] = []
        self.last_min_clearance: float = math.inf
        self.last_obs: np.ndarray | None = None
        self.last_raw_action: np.ndarray | None = None

    def _validate_weights(self) -> None:
        """检查 MLP 权重形状与有限性，杜绝维度错配或 NaN 污染。"""
        if self.obs_dim != OBS_DIM or self.act_dim != ACTION_DIM:
            raise ValueError(
                f"PPO 权重维度不匹配：期望 ({OBS_DIM}, {ACTION_DIM})，收到 ({self.obs_dim}, {self.act_dim})"
            )
        if self.w0.ndim != 2 or self.w0.shape[1] != OBS_DIM:
            raise ValueError(f"w0 形状非法：{self.w0.shape}")
        h0 = self.w0.shape[0]
        if self.b0.shape != (h0,):
            raise ValueError(f"b0 形状非法：{self.b0.shape}")
        if self.w1.ndim != 2 or self.w1.shape[1] != h0:
            raise ValueError(f"w1 形状非法：{self.w1.shape}")
        h1 = self.w1.shape[0]
        if self.b1.shape != (h1,):
            raise ValueError(f"b1 形状非法：{self.b1.shape}")
        if self.w2.shape != (ACTION_DIM, h1) or self.b2.shape != (ACTION_DIM,):
            raise ValueError(f"输出层形状非法：w2={self.w2.shape}, b2={self.b2.shape}")
        for name, arr in (
            ("w0", self.w0),
            ("b0", self.b0),
            ("w1", self.w1),
            ("b1", self.b1),
            ("w2", self.w2),
            ("b2", self.b2),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"PPO 权重 {name} 含非有限值（NaN/Inf）")

    def reset(self) -> None:
        """清空最近一次推理缓存状态。"""
        self.last_status = "IDLE"
        self.last_trajectory = []
        self.last_min_clearance = math.inf
        self.last_obs = None
        self.last_raw_action = None

    def forward_raw(self, obs: np.ndarray) -> np.ndarray:
        """纯 NumPy 前向传播 MLP（Linear -> Tanh -> Linear -> Tanh -> Linear）。"""
        x = np.asarray(obs, dtype=np.float32)
        h0 = np.tanh(x @ self.w0.T + self.b0)
        h1 = np.tanh(h0 @ self.w1.T + self.b1)
        out = h1 @ self.w2.T + self.b2
        return out

    def _safe_stop(self, status: str) -> tuple[float, float]:
        self.last_status = status
        self.last_trajectory = []
        return (0.0, 0.0)

    def _predict_short_arc(
        self,
        pose: tuple[float, float, float],
        cmd: tuple[float, float],
    ) -> list[tuple[float, float, float]]:
        """基于当前输出指令生成轻量恒速前向弧，供可视化或调试查看。"""
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        v, w = cmd
        dt = self.cfg.dt
        traj = [(x, y, yaw)]
        for _ in range(max(0, self.cfg.rollout_steps)):
            if abs(w) < 1e-6:
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt
            else:
                nyaw = yaw + w * dt
                r = v / w
                x += r * (math.sin(nyaw) - math.sin(yaw))
                y += r * (math.cos(yaw) - math.cos(nyaw))
                yaw = _wrap_angle(nyaw)
            traj.append((x, y, yaw))
        return traj

    def compute_cmd(
        self,
        pose: Any,
        vel: Any,
        path: Any,
        obstacles: Any = None,
        costmap: Any = None,
        *,
        dist_goal: float | None = None,
    ) -> tuple[float, float]:
        """执行单步确定性 PPO 推理并返回合法差速轮速度指令 (v, w)。"""
        del costmap  # 本策略直接消费 36 线激光与动态行人观测，无需栅格代价图
        if not _is_finite_seq(pose, 3) or not _is_finite_seq(vel, 2):
            return self._safe_stop("INVALID_INPUT")
        if path is None or isinstance(path, (str, bytes)):
            return self._safe_stop("EMPTY_PATH")
        clean_path: list[tuple[float, float]] = []
        try:
            for pt in path:
                if _is_finite_seq(pt, 2):
                    clean_path.append((float(pt[0]), float(pt[1])))
        except TypeError:
            return self._safe_stop("EMPTY_PATH")
        if not clean_path:
            return self._safe_stop("EMPTY_PATH")

        px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
        gx, gy = clean_path[-1]
        eff_dist = math.hypot(gx - px, gy - py) if dist_goal is None else float(dist_goal)
        if not math.isfinite(eff_dist):
            return self._safe_stop("INVALID_INPUT")
        if eff_dist <= self.cfg.goal_tolerance:
            self.last_status = "GOAL_REACHED"
            self.last_trajectory = [(px, py, pyaw)]
            return (0.0, 0.0)

        obs, min_clr, _, _ = build_observation_np(
            (px, py, pyaw),
            (float(vel[0]), float(vel[1])),
            clean_path,
            obstacles=obstacles,
            cfg=self.cfg,
        )
        if not np.all(np.isfinite(obs)):
            return self._safe_stop("NAN_OBS_FALLBACK")

        raw = self.forward_raw(obs)
        if not np.all(np.isfinite(raw)):
            return self._safe_stop("NAN_ACTION_FALLBACK")

        cmd = map_raw_action_to_cmd_np(raw, self.cfg, cur_vel=(float(vel[0]), float(vel[1])))
        if not (math.isfinite(cmd[0]) and math.isfinite(cmd[1])):
            return self._safe_stop("NAN_CMD_FALLBACK")

        self.last_obs = obs
        self.last_raw_action = raw
        self.last_min_clearance = min_clr
        self.last_status = "TRACKING"
        self.last_trajectory = self._predict_short_arc((px, py, pyaw), cmd)
        return cmd
