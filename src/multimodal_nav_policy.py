"""v6 多模态端到端导航策略（局部 32×32 双通道旋转栅格 CNN + 36 线激光 MLP，纯 NumPy 零依赖推理）。

架构概览：
1. 分支 1（空间局部视图）：机器人中心、航向对齐的 `32×32` 双通道 Egocentric Occupancy Grid
   （覆盖前向 `[-1.2, +3.6] m`、横向 `[-2.4, +2.4] m`，分辨率 `0.15 m/cell`）：
   - 通道 0：静态障碍物（墙体/家具/静态圆）软边界占据栅格；
   - 通道 1：动态行人因果恒速外推轨迹热力图（`t = 0.0, 0.4, 0.8, 1.2, 1.6 s` 衰减叠加）。
   经轻量 3 层 Strided Conv2D（`2→16→32→48`, `k=3, s=2, p=1`, ReLU）+ GlobalAvgPool
   （外加零参数的左右半区极性差 `left_mean - right_mean` 保留转向符号）输出 `96` 维空间特征。
2. 分支 2（几何与运动状态）：`36` 线归一化激光 + 近/远前瞻与终点相对位姿（8 维）+ 当前 `(v, w)`（2 维）
   共 `46` 维向量 → 2 层 MLP（`46→96→64`, Tanh）。
3. 融合头：`[96 + 64] = 160 → 128 → 2`（Tanh 挤压至差速轮速度空间，`v_min=0.0`）。

总 Actor 参数量约 `50,402`（纯 NumPy `.npz` 压缩体积 `< 220 KB`，远低于 `< 800 KB` 红线）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
from typing import Any, Sequence

import numpy as np

from rl_ppo_policy import (
    ACTION_DIM,
    DT,
    GOAL_DIST_SCALE,
    GOAL_TOL,
    LOOKAHEAD_FAR,
    LOOKAHEAD_NEAR,
    MAX_ACCEL_V,
    MAX_ACCEL_W,
    MAX_DECEL_V,
    MAX_LIDAR_RANGE,
    N_RAYS,
    NEAR_DIST_SCALE,
    PED_SENSOR_RANGE,
    ROBOT_RADIUS,
    V_MAX,
    V_MIN,
    W_MAX,
    _clamp,
    _compute_lidar_np,
    _is_finite_seq,
    _parse_obstacles_np,
    _select_path_targets,
    _wrap_angle,
)

# 多模态局部栅格与向量观测常量（单一真值，供 GPU 训练环境与纯 NumPy 推理共享）
GRID_SIZE = 32
GRID_RES = 0.15  # 32 * 0.15 = 4.8 m 覆盖范围
GRID_X_MIN = -1.20  # 车后 1.2 m，车前 3.6 m
GRID_Y_MIN = -2.40  # 左右各 2.4 m
GRID_CHANNELS = 2
GRID_PRED_TIMES: tuple[float, ...] = (0.0, 0.4, 0.8, 1.2, 1.6)
GRID_PRED_WEIGHTS: tuple[float, ...] = (1.00, 0.85, 0.70, 0.55, 0.40)

# 向量分支维度：36 线激光 + 近前瞻(3) + 远前瞻(2) + 终点(3) + 当前速度(2) = 46
VEC_OBS_DIM = N_RAYS + 3 + 2 + 3 + 2
CNN_OUT_CHANNELS = 48
CNN_FEAT_DIM = CNN_OUT_CHANNELS * 2  # GAP(48) + (Left_GAP - Right_GAP)(48)
DEFAULT_WEIGHTS_V6_PATH = pathlib.Path(__file__).resolve().parent / "multimodal_weights_v6.npz"
MAX_WEIGHTS_V6_BYTES = 800 * 1024  # 红线：提交到 Git 的 v6 推理权重必须 < 800 KB

# 预计算局部栅格单元中心坐标（机器人车体坐标系 [32, 32]）
# row 对应前向 +X，col 对应左向 +Y
_GRID_XS_1D = (GRID_X_MIN + (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) * GRID_RES).astype(np.float32)
_GRID_YS_1D = (GRID_Y_MIN + (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) * GRID_RES).astype(np.float32)
GRID_LOCAL_X_NP, GRID_LOCAL_Y_NP = np.meshgrid(_GRID_XS_1D, _GRID_YS_1D, indexing="ij")
GRID_LOCAL_X_NP = GRID_LOCAL_X_NP.astype(np.float32)
GRID_LOCAL_Y_NP = GRID_LOCAL_Y_NP.astype(np.float32)


@dataclass(frozen=True)
class MultimodalPolicyConfig:
    """v6 多模态导航策略纯 NumPy 推理配置（默认严格对齐仓库差速轮动力学）。"""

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


def _validate_mm_config(cfg: MultimodalPolicyConfig) -> None:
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
        raise ValueError("MultimodalPolicyConfig 数值参数必须为有限实数")
    if cfg.v_max <= 0.0 or cfg.v_min > cfg.v_max or cfg.w_max <= 0.0:
        raise ValueError("MultimodalPolicyConfig 速度边界非法")
    if cfg.max_accel_v <= 0.0 or cfg.max_decel_v <= 0.0 or cfg.max_accel_w <= 0.0:
        raise ValueError("MultimodalPolicyConfig 加减速度上限必须大于 0")
    if cfg.dt <= 0.0 or cfg.robot_radius < 0.0 or cfg.goal_tolerance < 0.0:
        raise ValueError("MultimodalPolicyConfig 时间步长/半径/容差非法")
    if cfg.max_lidar_range <= 0.0 or cfg.ped_sensor_range <= 0.0:
        raise ValueError("MultimodalPolicyConfig 传感器量程必须大于 0")
    if cfg.lookahead_near <= 0.0 or cfg.lookahead_far < cfg.lookahead_near:
        raise ValueError("MultimodalPolicyConfig 前瞻距离非法")


def build_egocentric_grid_np(
    pose: tuple[float, float, float],
    boxes: np.ndarray,
    circles: np.ndarray,
    *,
    robot_radius: float = ROBOT_RADIUS,
    ped_sensor_range: float = PED_SENSOR_RANGE,
) -> np.ndarray:
    """构建机器人中心旋转对齐的 `32×32` 双通道局部占据栅格（float32, [2, 32, 32]）。"""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c_y = np.float32(math.cos(yaw))
    s_y = np.float32(math.sin(yaw))

    # 局部栅格点映射到世界坐标：[32, 32]
    wx = np.float32(x) + c_y * GRID_LOCAL_X_NP - s_y * GRID_LOCAL_Y_NP
    wy = np.float32(y) + s_y * GRID_LOCAL_X_NP + c_y * GRID_LOCAL_Y_NP

    ch_static = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    ch_dyn = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    # 通道 0：静态 AABB 盒与静态圆（软边界衰减带宽 0.25 m）
    inv_band = np.float32(1.0 / 0.25)
    if boxes.shape[0] > 0:
        for i in range(boxes.shape[0]):
            x0, x1, y0, y1 = boxes[i, 0], boxes[i, 1], boxes[i, 2], boxes[i, 3]
            dx = np.maximum(np.maximum(x0 - wx, np.float32(0.0)), wx - x1)
            dy = np.maximum(np.maximum(y0 - wy, np.float32(0.0)), wy - y1)
            dist = np.hypot(dx, dy) - np.float32(robot_radius * 0.5)
            occ = np.clip(np.float32(1.0) - np.maximum(dist, np.float32(0.0)) * inv_band, np.float32(0.0), np.float32(1.0))
            ch_static = np.maximum(ch_static, occ)

    if circles.shape[0] > 0:
        st_mask = circles[:, 5] <= 0.5
        dy_mask = circles[:, 5] > 0.5
        if np.any(st_mask):
            for ox, oy, rad in circles[st_mask, :3]:
                dist = np.hypot(wx - ox, wy - oy) - rad - np.float32(robot_radius * 0.5)
                occ = np.clip(np.float32(1.0) - np.maximum(dist, np.float32(0.0)) * inv_band, np.float32(0.0), np.float32(1.0))
                ch_static = np.maximum(ch_static, occ)

        # 通道 1：动态行人因果恒速预测轨迹热力图（绝不偷看未来真实轨迹）
        if np.any(dy_mask):
            for ox, oy, rad, vx, vy, _ in circles[dy_mask]:
                if math.hypot(float(ox) - x, float(oy) - y) > ped_sensor_range + 1.0:
                    continue
                sigma = float(rad) + 0.16
                inv_2sig2 = np.float32(1.0 / (2.0 * sigma * sigma))
                for dt_p, w_p in zip(GRID_PRED_TIMES, GRID_PRED_WEIGHTS):
                    px = np.float32(ox + vx * dt_p)
                    py = np.float32(oy + vy * dt_p)
                    d2 = (wx - px) ** 2 + (wy - py) ** 2
                    heat = np.float32(w_p) * np.exp(-d2 * inv_2sig2)
                    ch_dyn = np.maximum(ch_dyn, heat)

    return np.stack([ch_static, np.clip(ch_dyn, np.float32(0.0), np.float32(1.0))], axis=0)


def build_multimodal_obs_np(
    pose: tuple[float, float, float],
    vel: tuple[float, float],
    path: Sequence[tuple[float, float]],
    obstacles: Any = None,
    cfg: MultimodalPolicyConfig | None = None,
    *,
    lidar_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """构建 (grid [2,32,32], vec [46], min_clearance)。"""
    eff_cfg = cfg if cfg is not None else MultimodalPolicyConfig()
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    cur_v, cur_w = float(vel[0]), float(vel[1])
    boxes, circles = _parse_obstacles_np(obstacles)

    grid = build_egocentric_grid_np(
        (x, y, yaw),
        boxes,
        circles,
        robot_radius=eff_cfg.robot_radius,
        ped_sensor_range=eff_cfg.ped_sensor_range,
    )

    vec = np.zeros(VEC_OBS_DIM, dtype=np.float32)
    if lidar_override is not None:
        vec[:N_RAYS] = np.clip(np.asarray(lidar_override, dtype=np.float32), 0.0, 1.0)
    else:
        lidar = _compute_lidar_np(x, y, yaw, boxes, circles, eff_cfg.max_lidar_range)
        vec[:N_RAYS] = lidar / np.float32(eff_cfg.max_lidar_range)

    near_pt, far_pt, goal_pt = _select_path_targets(
        x, y, path, eff_cfg.lookahead_near, eff_cfg.lookahead_far
    )
    dx_n, dy_n = near_pt[0] - x, near_pt[1] - y
    ang_n = _wrap_angle(math.atan2(dy_n, dx_n) - yaw)
    vec[36] = math.sin(ang_n)
    vec[37] = math.cos(ang_n)
    vec[38] = min(math.hypot(dx_n, dy_n), NEAR_DIST_SCALE) / NEAR_DIST_SCALE

    ang_f = _wrap_angle(math.atan2(far_pt[1] - y, far_pt[0] - x) - yaw)
    vec[39] = math.sin(ang_f)
    vec[40] = math.cos(ang_f)

    dx_g, dy_g = goal_pt[0] - x, goal_pt[1] - y
    ang_g = _wrap_angle(math.atan2(dy_g, dx_g) - yaw)
    vec[41] = math.sin(ang_g)
    vec[42] = math.cos(ang_g)
    vec[43] = min(math.hypot(dx_g, dy_g), GOAL_DIST_SCALE) / GOAL_DIST_SCALE

    vec[44] = _clamp(cur_v / eff_cfg.v_max, 0.0, 1.0)
    vec[45] = _clamp(cur_w / eff_cfg.w_max, -1.0, 1.0)

    best = math.inf
    if boxes.shape[0] > 0:
        dx = np.maximum(np.maximum(boxes[:, 0] - x, 0.0), x - boxes[:, 1])
        dy = np.maximum(np.maximum(boxes[:, 2] - y, 0.0), y - boxes[:, 3])
        best = min(best, float(np.min(np.hypot(dx, dy))) - eff_cfg.robot_radius)
    if circles.shape[0] > 0:
        d = np.hypot(circles[:, 0] - x, circles[:, 1] - y) - circles[:, 2] - eff_cfg.robot_radius
        best = min(best, float(np.min(d)))
    return grid, vec, best


def _conv2d_s2_p1_relu_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """纯 NumPy 高速 `kernel=3, stride=2, padding=1` Conv2D + ReLU（严格对齐 PyTorch）。

    Args:
        x: `[C_in, H, W]` float32 输入特征图。
        weight: `[C_out, C_in, 3, 3]` float32 卷积核。
        bias: `[C_out]` float32 偏置。
    """
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    # sliding_window_view 生成 [C_in, H, W, 3, 3]，按 stride=2 取样
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    sampled = windows[:, ::2, ::2, :, :]  # [C_in, H_out, W_out, 3, 3]
    h_out, w_out = sampled.shape[1], sampled.shape[2]
    # 转为 im2col 矩阵走 BLAS SGEMM，CPU 单拍极速
    col = sampled.transpose(1, 2, 0, 3, 4).reshape(h_out * w_out, c_in * 9)
    w_mat = weight.reshape(c_out, c_in * 9)
    out = col @ w_mat.T + bias  # [H_out*W_out, C_out]
    out = np.maximum(out, np.float32(0.0))
    return out.T.reshape(c_out, h_out, w_out).astype(np.float32, copy=False)


def _map_raw_to_cmd_mm(
    raw_action: np.ndarray,
    cfg: MultimodalPolicyConfig,
    cur_vel: tuple[float, float] | None = None,
) -> tuple[float, float]:
    u_v, u_w = float(raw_action[0]), float(raw_action[1])
    if not (math.isfinite(u_v) and math.isfinite(u_w)):
        return (0.0, 0.0)
    a_v = math.tanh(_clamp(u_v, -12.0, 12.0))
    a_w = math.tanh(_clamp(u_w, -12.0, 12.0))
    cmd_v = _clamp(cfg.v_min + 0.5 * (a_v + 1.0) * (cfg.v_max - cfg.v_min), cfg.v_min, cfg.v_max)
    cmd_w = _clamp(a_w * cfg.w_max, -cfg.w_max, cfg.w_max)
    if cfg.apply_accel_limit and cur_vel is not None:
        cv = _clamp(float(cur_vel[0]), cfg.v_min, cfg.v_max)
        cw = _clamp(float(cur_vel[1]), -cfg.w_max, cfg.w_max)
        cmd_v = _clamp(cmd_v, max(cfg.v_min, cv - cfg.max_decel_v * cfg.dt), min(cfg.v_max, cv + cfg.max_accel_v * cfg.dt))
        cmd_w = _clamp(cmd_w, max(-cfg.w_max, cw - cfg.max_accel_w * cfg.dt), min(cfg.w_max, cw + cfg.max_accel_w * cfg.dt))
    return (cmd_v, cmd_w)


class MultimodalNavPolicy:
    """基于 `.npz` 权重的纯 NumPy v6 多模态（局部栅格 CNN + 激光 MLP）推理策略。"""

    def __init__(
        self,
        weights_path: str | pathlib.Path | None = None,
        config: MultimodalPolicyConfig | None = None,
    ) -> None:
        cfg = config if config is not None else MultimodalPolicyConfig()
        _validate_mm_config(cfg)
        self.cfg = cfg
        path = pathlib.Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_V6_PATH
        if not path.exists():
            raise FileNotFoundError(f"未找到 v6 多模态推理权重：{path}")
        self.weights_path = path
        self.weights_bytes = path.stat().st_size

        with np.load(path, allow_pickle=False) as d:
            self.conv1_w = np.asarray(d["conv1_w"], dtype=np.float32)
            self.conv1_b = np.asarray(d["conv1_b"], dtype=np.float32)
            self.conv2_w = np.asarray(d["conv2_w"], dtype=np.float32)
            self.conv2_b = np.asarray(d["conv2_b"], dtype=np.float32)
            self.conv3_w = np.asarray(d["conv3_w"], dtype=np.float32)
            self.conv3_b = np.asarray(d["conv3_b"], dtype=np.float32)
            self.vec0_w = np.asarray(d["vec0_w"], dtype=np.float32)
            self.vec0_b = np.asarray(d["vec0_b"], dtype=np.float32)
            self.vec1_w = np.asarray(d["vec1_w"], dtype=np.float32)
            self.vec1_b = np.asarray(d["vec1_b"], dtype=np.float32)
            self.fuse0_w = np.asarray(d["fuse0_w"], dtype=np.float32)
            self.fuse0_b = np.asarray(d["fuse0_b"], dtype=np.float32)
            self.head_w = np.asarray(d["head_w"], dtype=np.float32)
            self.head_b = np.asarray(d["head_b"], dtype=np.float32)

        self._validate_weights()
        self.last_status: str = "IDLE"
        self.last_trajectory: list[tuple[float, float, float]] = []
        self.last_min_clearance: float = math.inf
        self.last_grid: np.ndarray | None = None
        self.last_vec: np.ndarray | None = None
        self.last_raw_action: np.ndarray | None = None

    def _validate_weights(self) -> None:
        if self.conv1_w.ndim != 4 or self.conv1_w.shape[1:] != (GRID_CHANNELS, 3, 3):
            raise ValueError(f"conv1_w 形状非法：{self.conv1_w.shape}")
        if self.conv2_w.ndim != 4 or self.conv2_w.shape[1] != self.conv1_w.shape[0] or self.conv2_w.shape[2:] != (3, 3):
            raise ValueError(f"conv2_w 形状非法：{self.conv2_w.shape}")
        if self.conv3_w.ndim != 4 or self.conv3_w.shape[1] != self.conv2_w.shape[0] or self.conv3_w.shape[2:] != (3, 3):
            raise ValueError(f"conv3_w 形状非法：{self.conv3_w.shape}")
        c_out = self.conv3_w.shape[0]
        if self.vec0_w.ndim != 2 or self.vec0_w.shape[1] != VEC_OBS_DIM:
            raise ValueError(f"vec0_w 形状非法：{self.vec0_w.shape}")
        if self.vec1_w.ndim != 2 or self.vec1_w.shape[1] != self.vec0_w.shape[0]:
            raise ValueError(f"vec1_w 形状非法：{self.vec1_w.shape}")
        expected_fuse_in = c_out * 2 + self.vec1_w.shape[0]
        if self.fuse0_w.ndim != 2 or self.fuse0_w.shape[1] != expected_fuse_in:
            raise ValueError(f"fuse0_w 形状非法：期望输入 {expected_fuse_in}，实际 {self.fuse0_w.shape}")
        if self.head_w.shape != (ACTION_DIM, self.fuse0_w.shape[0]):
            raise ValueError(f"head_w 形状非法：{self.head_w.shape}")
        for name, arr in (
            ("conv1_w", self.conv1_w), ("conv1_b", self.conv1_b),
            ("conv2_w", self.conv2_w), ("conv2_b", self.conv2_b),
            ("conv3_w", self.conv3_w), ("conv3_b", self.conv3_b),
            ("vec0_w", self.vec0_w), ("vec0_b", self.vec0_b),
            ("vec1_w", self.vec1_w), ("vec1_b", self.vec1_b),
            ("fuse0_w", self.fuse0_w), ("fuse0_b", self.fuse0_b),
            ("head_w", self.head_w), ("head_b", self.head_b),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"v6 权重 {name} 含 NaN/Inf")

    def reset(self) -> None:
        self.last_status = "IDLE"
        self.last_trajectory = []
        self.last_min_clearance = math.inf
        self.last_grid = None
        self.last_vec = None
        self.last_raw_action = None

    def encode_grid_np(self, grid: np.ndarray) -> np.ndarray:
        """执行 3 层 Strided Conv2D + GlobalAvgPool（含左右半区差值极性）。"""
        g = np.asarray(grid, dtype=np.float32)
        h1 = _conv2d_s2_p1_relu_np(g, self.conv1_w, self.conv1_b)  # [16, 16, 16]
        h2 = _conv2d_s2_p1_relu_np(h1, self.conv2_w, self.conv2_b)  # [32, 8, 8]
        h3 = _conv2d_s2_p1_relu_np(h2, self.conv3_w, self.conv3_b)  # [48, 4, 4]
        gap = np.mean(h3, axis=(1, 2))  # GlobalAvgPool [48]
        # col 对应 +Y 左向：右半区为 [:, :, :mid]，左半区为 [:, :, mid:]
        mid = h3.shape[2] // 2
        lr_diff = np.mean(h3[:, :, mid:], axis=(1, 2)) - np.mean(h3[:, :, :mid], axis=(1, 2))
        return np.concatenate([gap, lr_diff], axis=0).astype(np.float32)

    def forward_raw(self, grid: np.ndarray, vec: np.ndarray) -> np.ndarray:
        """纯 NumPy 多模态前向推理，返回未挤压 pre-tanh 动作 [2]。"""
        cnn_feat = self.encode_grid_np(grid)
        v = np.asarray(vec, dtype=np.float32)
        v0 = np.tanh(v @ self.vec0_w.T + self.vec0_b)
        v1 = np.tanh(v0 @ self.vec1_w.T + self.vec1_b)
        fused = np.concatenate([cnn_feat, v1], axis=0)
        f0 = np.tanh(fused @ self.fuse0_w.T + self.fuse0_b)
        return (f0 @ self.head_w.T + self.head_b).astype(np.float32)

    def _safe_stop(self, status: str) -> tuple[float, float]:
        self.last_status = status
        self.last_trajectory = []
        return (0.0, 0.0)

    def _predict_short_arc(self, pose: tuple[float, float, float], cmd: tuple[float, float]) -> list[tuple[float, float, float]]:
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
        lidar_override: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """单拍多模态端到端推理接口（兼容 DWA/MPPI/PPO/ShieldedPolicy）。"""
        del costmap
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

        grid, vec, min_clr = build_multimodal_obs_np(
            (px, py, pyaw),
            (float(vel[0]), float(vel[1])),
            clean_path,
            obstacles=obstacles,
            cfg=self.cfg,
            lidar_override=lidar_override,
        )
        if not (np.all(np.isfinite(grid)) and np.all(np.isfinite(vec))):
            return self._safe_stop("NAN_OBS_FALLBACK")

        raw = self.forward_raw(grid, vec)
        if not np.all(np.isfinite(raw)):
            return self._safe_stop("NAN_ACTION_FALLBACK")

        cmd = _map_raw_to_cmd_mm(raw, self.cfg, cur_vel=(float(vel[0]), float(vel[1])))
        if not (math.isfinite(cmd[0]) and math.isfinite(cmd[1])):
            return self._safe_stop("NAN_CMD_FALLBACK")

        self.last_grid = grid
        self.last_vec = vec
        self.last_raw_action = raw
        self.last_min_clearance = min_clr
        self.last_status = "TRACKING"
        self.last_trajectory = self._predict_short_arc((px, py, pyaw), cmd)
        return cmd
