"""GPU 向量化 2D 动态避障 PPO 训练环境（PyTorch CUDA，B = 512–1024 并行）。

核心设计：
1. 严格对齐 `src/rl_ppo_policy.py` 的 64 维因果观测规范与差速轮运动学边界
   （v_min=0.0、v_max=0.70、w_max=1.10、加减速度限幅、exact arc 积分），保证零训练-推理偏差；
2. 零基准作弊（Pure Procedural Domain Randomization）：
   全部训练场景均按 5 类随机原型动态生成（横穿走廊、迎面/超车、密集群穿、
   急转/S 弯、随机静态家具/立柱房间），绝不硬编码 8 个基准评估场景坐标；
3. 全向量化动态行人物理：同时支持 `constant_velocity`（带弹性边界反弹）与
   `ping_pong`（含相位偏移与端点停顿），严格复现 `dynamic_obstacles.py` 运动语义；
4. 观测噪声域随机化：支持轻量激光测距与行人速度观测噪声，提升跨场景鲁棒性。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from rl_ppo_policy import (
    ACTION_DIM,
    DT,
    GOAL_DIST_SCALE,
    GOAL_TOL,
    K_NEAREST_PEDS,
    LOOKAHEAD_FAR,
    LOOKAHEAD_NEAR,
    MAX_ACCEL_V,
    MAX_ACCEL_W,
    MAX_DECEL_V,
    MAX_LIDAR_RANGE,
    N_RAYS,
    NEAR_DIST_SCALE,
    OBS_DIM,
    PED_RADIUS_SCALE,
    PED_SENSOR_RANGE,
    PED_VEL_SCALE,
    RAY_ANGLES_NP,
    ROBOT_RADIUS,
    V_MAX,
    V_MIN,
    W_MAX,
)

ROOM_HALF = 4.0
WALL_THICKNESS = 0.12
PED_BOUNDS = (-3.75, 3.75, -3.75, 3.75)

# 单环境张量容量上限：4 面外墙 + 最多 8 个随机家具/立柱盒
MAX_STATIC_BOXES = 12
MAX_DYNAMIC_PEDS = 4
MAX_PATH_PTS = 24


def _build_room_walls_np(room_half: float = ROOM_HALF) -> np.ndarray:
    t = WALL_THICKNESS
    h = float(room_half)
    return np.asarray(
        [
            [-h - t, h + t, h, h + t],
            [-h - t, h + t, -h - t, -h],
            [h, h + t, -h, h],
            [-h - t, -h, -h, h],
        ],
        dtype=np.float32,
    )


def _resample_polyline_np(points: list[tuple[float, float]], target_n: int = MAX_PATH_PTS) -> np.ndarray:
    """将折线均匀重采样到固定长度 target_n，便于 GPU 批量张量对齐。"""
    pts = np.asarray(points, dtype=np.float32)
    seg = np.diff(pts, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)]).astype(np.float32)
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], target_n, axis=0)
    s = np.linspace(0.0, total, target_n, dtype=np.float32)
    xs = np.interp(s, cum, pts[:, 0]).astype(np.float32)
    ys = np.interp(s, cum, pts[:, 1]).astype(np.float32)
    return np.stack([xs, ys], axis=-1)


def _point_to_polyline_min_dist_np(px: float, py: float, poly: np.ndarray) -> float:
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    ab2_safe = np.where(ab2 > 1e-9, ab2, 1.0)
    ap_x = px - a[:, 0]
    ap_y = py - a[:, 1]
    t = np.clip((ap_x * ab[:, 0] + ap_y * ab[:, 1]) / ab2_safe, 0.0, 1.0)
    cx = a[:, 0] + t * ab[:, 0]
    cy = a[:, 1] + t * ab[:, 1]
    return float(np.min(np.hypot(px - cx, py - cy)))


def _box_to_polyline_min_dist_np(box: tuple[float, float, float, float], poly: np.ndarray) -> float:
    """估算 AABB 盒与重采样参考折线的最小距离（用于保证走廊物理可通行）。"""
    x0, x1, y0, y1 = box
    dx = np.maximum(np.maximum(x0 - poly[:, 0], 0.0), poly[:, 0] - x1)
    dy = np.maximum(np.maximum(y0 - poly[:, 1], 0.0), poly[:, 1] - y1)
    return float(np.min(np.hypot(dx, dy)))


class GPUDynamicAvoidEnv:
    """在 RTX 5090 CUDA 上并行仿真 B 个随机动态避障环境的向量化训练器。"""

    def __init__(
        self,
        num_envs: int = 1024,
        *,
        device: str = "cuda:0",
        max_steps: int = 240,
        seed: int = 42,
        eval_mode: bool = False,
        obs_noise: bool = True,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.max_steps = int(max_steps)
        self.eval_mode = bool(eval_mode)
        self.obs_noise = bool(obs_noise)
        self.dt = float(DT)
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(seed)

        self.ray_cos = torch.from_numpy(np.cos(RAY_ANGLES_NP).astype(np.float32)).to(self.device)
        self.ray_sin = torch.from_numpy(np.sin(RAY_ANGLES_NP).astype(np.float32)).to(self.device)
        self.walls_np = _build_room_walls_np(ROOM_HALF)

        # 环境状态张量
        b = self.num_envs
        self.pose = torch.zeros((b, 3), device=self.device, dtype=torch.float32)
        self.vel = torch.zeros((b, 2), device=self.device, dtype=torch.float32)
        self.prev_vel = torch.zeros((b, 2), device=self.device, dtype=torch.float32)
        self.step_count = torch.zeros(b, device=self.device, dtype=torch.int64)
        self.sim_time = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.prev_s_rem = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.prev_goal_dist = torch.zeros(b, device=self.device, dtype=torch.float32)

        # 静态 AABB 盒 [B, MAX_STATIC_BOXES, 4]（默认无效盒放在远处）
        self.boxes = torch.zeros((b, MAX_STATIC_BOXES, 4), device=self.device, dtype=torch.float32)
        # 参考路径点 [B, MAX_PATH_PTS, 2] 与每点到终点的累计余距 [B, MAX_PATH_PTS]
        self.paths = torch.zeros((b, MAX_PATH_PTS, 2), device=self.device, dtype=torch.float32)
        self.cum_rem = torch.zeros((b, MAX_PATH_PTS), device=self.device, dtype=torch.float32)

        # 动态行人参数张量 [B, MAX_DYNAMIC_PEDS, ...]
        self.ped_active = torch.zeros((b, MAX_DYNAMIC_PEDS), device=self.device, dtype=torch.bool)
        self.ped_mode_pp = torch.zeros((b, MAX_DYNAMIC_PEDS), device=self.device, dtype=torch.bool)
        self.ped_start = torch.zeros((b, MAX_DYNAMIC_PEDS, 2), device=self.device, dtype=torch.float32)
        self.ped_end = torch.zeros((b, MAX_DYNAMIC_PEDS, 2), device=self.device, dtype=torch.float32)
        self.ped_vel0 = torch.zeros((b, MAX_DYNAMIC_PEDS, 2), device=self.device, dtype=torch.float32)
        self.ped_speed = torch.zeros((b, MAX_DYNAMIC_PEDS), device=self.device, dtype=torch.float32)
        self.ped_dwell = torch.zeros((b, MAX_DYNAMIC_PEDS), device=self.device, dtype=torch.float32)
        self.ped_phase = torch.zeros((b, MAX_DYNAMIC_PEDS), device=self.device, dtype=torch.float32)
        self.ped_radius = torch.full((b, MAX_DYNAMIC_PEDS), 0.22, device=self.device, dtype=torch.float32)

        # 统计缓冲（供 PPO 训练与留出评估记录真实回合成功率 / 碰撞率 / 奖励 / 最小净距）
        self.ep_return = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.ep_len = torch.zeros(b, device=self.device, dtype=torch.int64)
        self.ep_min_clr = torch.full((b,), 10.0, device=self.device, dtype=torch.float32)
        self.last_done_return = torch.zeros(b, device=self.device, dtype=torch.float32)
        self.last_done_len = torch.zeros(b, device=self.device, dtype=torch.int64)
        self.last_done_min_clr = torch.full((b,), 10.0, device=self.device, dtype=torch.float32)
        self.last_done_reached = torch.zeros(b, device=self.device, dtype=torch.bool)
        self.last_done_collided = torch.zeros(b, device=self.device, dtype=torch.bool)
        self.last_done_timeout = torch.zeros(b, device=self.device, dtype=torch.bool)

        # 预置场景池（在 CPU 快速批量生成随机化样本，reset 时零阻塞随机抽取/循环更新）
        # 5090 训练 10M 步期间不断刷新样本池，确保超高多样性且不卡 CPU-GPU 流水线
        self.pool_size = max(4096, b * 4)
        self._build_scene_pool(self.pool_size)

        all_idx = torch.arange(b, device=self.device, dtype=torch.int64)
        self.reset_envs(all_idx)

    def _sample_single_scene(self) -> dict[str, Any]:
        """按 5 类随机原型生成 1 个纯程序化、保证物理可通行的动态避障场景。"""
        rng = self.rng
        boxes = np.full((MAX_STATIC_BOXES, 4), [100.0, 101.0, 100.0, 101.0], dtype=np.float32)
        boxes[:4] = self.walls_np

        p_active = np.zeros(MAX_DYNAMIC_PEDS, dtype=bool)
        p_pp = np.zeros(MAX_DYNAMIC_PEDS, dtype=bool)
        p_start = np.zeros((MAX_DYNAMIC_PEDS, 2), dtype=np.float32)
        p_end = np.zeros((MAX_DYNAMIC_PEDS, 2), dtype=np.float32)
        p_vel0 = np.zeros((MAX_DYNAMIC_PEDS, 2), dtype=np.float32)
        p_speed = np.zeros(MAX_DYNAMIC_PEDS, dtype=np.float32)
        p_dwell = np.zeros(MAX_DYNAMIC_PEDS, dtype=np.float32)
        p_phase = np.zeros(MAX_DYNAMIC_PEDS, dtype=np.float32)
        p_radius = np.full(MAX_DYNAMIC_PEDS, 0.22, dtype=np.float32)

        arch_roll = float(rng.random())
        if arch_roll < 0.25:
            arch = 0  # 横穿/斜穿走廊
        elif arch_roll < 0.50:
            arch = 1  # 迎面逼近 + 慢速同向超车
        elif arch_roll < 0.72:
            arch = 2  # 多人混合穿行（2–4 人）
        elif arch_roll < 0.86:
            arch = 3  # 急转 L 弯 / S 弯 + 行人
        else:
            arch = 4  # 随机静态家具/立柱 + 行人

        # 随机生成房间内安全折线路径（起点与终点均距墙 >= 0.65 m）
        def _rand_pt(lo: float = -3.15, hi: float = 3.15) -> tuple[float, float]:
            return (float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi)))

        if arch in (0, 1, 2):
            for _ in range(30):
                st = _rand_pt(-3.10, 3.10)
                gl = _rand_pt(-3.10, 3.10)
                if math.hypot(gl[0] - st[0], gl[1] - st[1]) >= 2.6:
                    break
            waypoints = [st, gl]
        elif arch == 3:
            if rng.random() < 0.55:
                # 随机 L 弯（转角 65°–125°）
                for _ in range(30):
                    p0 = _rand_pt(-2.85, 2.85)
                    p1 = _rand_pt(-2.35, 2.35)
                    p2 = _rand_pt(-2.85, 2.85)
                    d1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    d2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    if d1 >= 1.5 and d2 >= 1.5:
                        v1x, v1y = (p1[0] - p0[0]) / d1, (p1[1] - p0[1]) / d1
                        v2x, v2y = (p2[0] - p1[0]) / d2, (p2[1] - p1[1]) / d2
                        cos_a = float(np.clip(v1x * v2x + v1y * v2y, -1.0, 1.0))
                        if -0.60 <= cos_a <= 0.45:
                            break
                waypoints = [p0, p1, p2]
            else:
                # 随机 S 弯
                ang = float(rng.uniform(-math.pi, math.pi))
                ca, sa = math.cos(ang), math.sin(ang)
                lat = float(rng.uniform(0.95, 1.80)) * (1.0 if rng.random() < 0.5 else -1.0)
                half_l = float(rng.uniform(1.85, 2.65))
                mid_x, mid_y = float(rng.uniform(-0.55, 0.55)), float(rng.uniform(-0.55, 0.55))
                local = [
                    (-half_l, -0.5 * lat),
                    (-0.32 * half_l, -0.5 * lat),
                    (0.32 * half_l, +0.5 * lat),
                    (half_l, +0.5 * lat),
                ]
                waypoints = [
                    (
                        float(np.clip(mid_x + ca * lx - sa * ly, -3.25, 3.25)),
                        float(np.clip(mid_y + sa * lx + ca * ly, -3.25, 3.25)),
                    )
                    for lx, ly in local
                ]
        else:
            # 家具房间原型：2–3 段随机折线，先定路径再安全放置非阻断随机家具 AABB
            for _ in range(30):
                p0 = _rand_pt(-2.85, 2.85)
                p1 = _rand_pt(-2.15, 2.15)
                p2 = _rand_pt(-2.15, 2.15)
                p3 = _rand_pt(-2.85, 2.85)
                d1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                d2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                d3 = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
                if d1 >= 1.1 and d2 >= 1.4 and d3 >= 1.1:
                    break
            waypoints = [p0, p1, p2, p3] if rng.random() < 0.6 else [p0, p1, p3]

        poly = _resample_polyline_np(waypoints, MAX_PATH_PTS)
        seg = np.diff(poly, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        cum_rem = np.zeros(MAX_PATH_PTS, dtype=np.float32)
        cum_rem[:-1] = np.cumsum(seg_len[::-1])[::-1]

        # 家具原型：随机放置 4–8 个 AABB 障碍（保证距参考路径 >= 0.48 m，通道物理可通行）
        if arch == 4:
            n_boxes = int(rng.integers(4, 9))
            placed = 0
            for _ in range(80):
                if placed >= n_boxes:
                    break
                bw = float(rng.uniform(0.35, 1.55))
                bh = float(rng.uniform(0.35, 1.15))
                cx = float(rng.uniform(-3.2, 3.2))
                cy = float(rng.uniform(-3.2, 3.2))
                cand = (
                    max(-3.85, cx - 0.5 * bw),
                    min(3.85, cx + 0.5 * bw),
                    max(-3.85, cy - 0.5 * bh),
                    min(3.85, cy + 0.5 * bh),
                )
                clr_min = float(rng.uniform(0.46, 0.72))
                if _box_to_polyline_min_dist_np(cand, poly) >= clr_min:
                    boxes[4 + placed] = np.asarray(cand, dtype=np.float32)
                    placed += 1
        elif arch in (0, 3) and rng.random() < 0.25:
            # 偶尔加入 1–2 个随机小柱子增强静动态混避泛化
            placed = 0
            for _ in range(25):
                if placed >= 2:
                    break
                hw = float(rng.uniform(0.18, 0.42))
                cx, cy = _rand_pt(-2.9, 2.9)
                cand = (cx - hw, cx + hw, cy - hw, cy + hw)
                if _box_to_polyline_min_dist_np(cand, poly) >= 0.52:
                    boxes[4 + placed] = np.asarray(cand, dtype=np.float32)
                    placed += 1

        # 初始位姿与航向随机化
        sx, sy = float(poly[0, 0]), float(poly[0, 1])
        path_yaw = math.atan2(float(poly[1, 1] - poly[0, 1]), float(poly[1, 0] - poly[0, 0]))
        if rng.random() < 0.28:
            syaw = path_yaw + float(rng.uniform(-math.pi, math.pi))
        else:
            syaw = path_yaw + float(rng.uniform(-0.45, 0.45))
        syaw = math.atan2(math.sin(syaw), math.cos(syaw))
        sv0 = float(rng.uniform(0.0, 0.35)) if rng.random() < 0.35 else 0.0
        sw0 = float(rng.uniform(-0.25, 0.25)) if rng.random() < 0.25 else 0.0

        # 生成动态行人（严格随机参数，覆盖恒速、往返、迎面、斜切、同向超车与拥挤穿行）
        if arch == 0:
            n_ped = int(rng.integers(1, 3))
        elif arch == 1:
            n_ped = int(rng.integers(1, 3))
        elif arch == 2:
            n_ped = int(rng.integers(2, 5))
        elif arch == 3:
            n_ped = int(rng.integers(1, 3))
        else:
            n_ped = int(rng.integers(1, 3))

        for k in range(n_ped):
            t_idx = int(rng.integers(5, MAX_PATH_PTS - 3))
            anchor_x, anchor_y = float(poly[t_idx, 0]), float(poly[t_idx, 1])
            seg_i = min(t_idx, MAX_PATH_PTS - 2)
            tx = float(poly[seg_i + 1, 0] - poly[seg_i, 0])
            ty = float(poly[seg_i + 1, 1] - poly[seg_i, 1])
            tn = math.hypot(tx, ty)
            tx, ty = (tx / tn, ty / tn) if tn > 1e-6 else (1.0, 0.0)
            nx, ny = -ty, tx
            rad = float(rng.uniform(0.18, 0.26))
            spd = float(rng.uniform(0.22, 0.68))

            # 根据原型选择行人运动类型
            is_headon = (arch == 1 and k == 0 and rng.random() < 0.70) or (arch == 2 and k == 1 and rng.random() < 0.50)
            is_overtake = arch == 1 and not is_headon and rng.random() < 0.55
            if is_headon:
                # 恒速迎面行人（沿路径反方向靠近，小横向偏移）
                lat_off = float(rng.uniform(-0.32, 0.32))
                ahead_dist = float(rng.uniform(1.8, 3.8))
                idx_a = min(MAX_PATH_PTS - 1, max(8, t_idx))
                px = float(np.clip(poly[idx_a, 0] + nx * lat_off, -3.45, 3.45))
                py = float(np.clip(poly[idx_a, 1] + ny * lat_off, -3.45, 3.45))
                if math.hypot(px - sx, py - sy) < max(1.4, 0.45 * ahead_dist):
                    px = float(np.clip(poly[-2, 0] + nx * lat_off, -3.45, 3.45))
                    py = float(np.clip(poly[-2, 1] + ny * lat_off, -3.45, 3.45))
                h_spd = float(rng.uniform(0.24, 0.58))
                p_active[k] = True
                p_pp[k] = False
                p_start[k] = (px, py)
                p_vel0[k] = (-tx * h_spd, -ty * h_spd)
                p_speed[k] = h_spd
                p_radius[k] = rad
            elif is_overtake:
                # 同向低速行人（需要侧向超车）
                lat_off = float(rng.uniform(-0.22, 0.22))
                s_idx = int(rng.integers(5, 11))
                px = float(np.clip(poly[s_idx, 0] + nx * lat_off, -3.45, 3.45))
                py = float(np.clip(poly[s_idx, 1] + ny * lat_off, -3.45, 3.45))
                if math.hypot(px - sx, py - sy) < 0.85:
                    continue
                o_spd = float(rng.uniform(0.08, 0.28))
                p_active[k] = True
                p_pp[k] = False
                p_start[k] = (px, py)
                p_vel0[k] = (tx * o_spd, ty * o_spd)
                p_speed[k] = o_spd
                p_radius[k] = rad
            elif rng.random() < 0.62:
                # 往返 ping_pong 横穿/斜穿行人
                half_span = float(rng.uniform(0.85, 1.55))
                skew = float(rng.uniform(-0.45, 0.45))
                dir_x = nx + skew * tx
                dir_y = ny + skew * ty
                dn = math.hypot(dir_x, dir_y)
                dir_x, dir_y = dir_x / dn, dir_y / dn
                if rng.random() < 0.5:
                    dir_x, dir_y = -dir_x, -dir_y
                s_pt = (
                    float(np.clip(anchor_x - dir_x * half_span, -3.45, 3.45)),
                    float(np.clip(anchor_y - dir_y * half_span, -3.45, 3.45)),
                )
                e_pt = (
                    float(np.clip(anchor_x + dir_x * half_span, -3.45, 3.45)),
                    float(np.clip(anchor_y + dir_y * half_span, -3.45, 3.45)),
                )
                if math.hypot(e_pt[0] - s_pt[0], e_pt[1] - s_pt[1]) < 0.6:
                    continue
                p_active[k] = True
                p_pp[k] = True
                p_start[k] = s_pt
                p_end[k] = e_pt
                p_speed[k] = spd
                p_dwell[k] = float(rng.uniform(0.0, 0.35)) if rng.random() < 0.35 else 0.0
                p_phase[k] = float(rng.uniform(0.0, 4.0))
                p_radius[k] = rad
            else:
                # 恒速斜向切入行人（带弹性反弹）
                ang = math.atan2(ny, nx) + float(rng.uniform(-0.75, 0.75)) + (math.pi if rng.random() < 0.5 else 0.0)
                vx, vy = math.cos(ang) * spd, math.sin(ang) * spd
                lead_t = float(rng.uniform(1.0, 3.2))
                px = float(np.clip(anchor_x - vx * lead_t, -3.45, 3.45))
                py = float(np.clip(anchor_y - vy * lead_t, -3.45, 3.45))
                if math.hypot(px - sx, py - sy) < 0.90:
                    continue
                p_active[k] = True
                p_pp[k] = False
                p_start[k] = (px, py)
                p_vel0[k] = (vx, vy)
                p_speed[k] = spd
                p_radius[k] = rad

            # 出生点防重叠保护：确保 t=0 不与机器人重合（避免不可解瞬死噪声）
            if p_active[k]:
                if p_pp[k]:
                    dxp, dyp = p_end[k] - p_start[k]
                    dp = float(math.hypot(dxp, dyp))
                    if dp > 1e-6 and p_speed[k] > 1e-6:
                        leg = dp / float(p_speed[k])
                        half_p = leg + float(p_dwell[k])
                        ph = float(p_phase[k]) % (2.0 * half_p)
                        if ph < leg:
                            fx, fy = p_start[k] + (p_end[k] - p_start[k]) * (ph / leg)
                        elif ph < half_p:
                            fx, fy = p_end[k]
                        elif (ph - half_p) < leg:
                            fx, fy = p_end[k] - (p_end[k] - p_start[k]) * ((ph - half_p) / leg)
                        else:
                            fx, fy = p_start[k]
                        if math.hypot(float(fx) - sx, float(fy) - sy) < (0.85 + p_radius[k]):
                            p_active[k] = False
                else:
                    if math.hypot(float(p_start[k, 0]) - sx, float(p_start[k, 1]) - sy) < (0.85 + p_radius[k]):
                        p_active[k] = False

        return {
            "pose": np.asarray([sx, sy, syaw], dtype=np.float32),
            "vel": np.asarray([sv0, sw0], dtype=np.float32),
            "boxes": boxes,
            "path": poly,
            "cum_rem": cum_rem,
            "p_active": p_active,
            "p_pp": p_pp,
            "p_start": p_start,
            "p_end": p_end,
            "p_vel0": p_vel0,
            "p_speed": p_speed,
            "p_dwell": p_dwell,
            "p_phase": p_phase,
            "p_radius": p_radius,
        }

    def _build_scene_pool(self, pool_size: int) -> None:
        """批量预生成一个大型随机场景池并常驻 GPU，供毫秒级并行 reset。"""
        scenes = [self._sample_single_scene() for _ in range(pool_size)]

        def _stack(key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.from_numpy(np.stack([s[key] for s in scenes], axis=0)).to(device=self.device, dtype=dtype)

        self.pool_pose = _stack("pose")
        self.pool_vel = _stack("vel")
        self.pool_boxes = _stack("boxes")
        self.pool_paths = _stack("path")
        self.pool_cum_rem = _stack("cum_rem")
        self.pool_p_active = _stack("p_active", torch.bool)
        self.pool_p_pp = _stack("p_pp", torch.bool)
        self.pool_p_start = _stack("p_start")
        self.pool_p_end = _stack("p_end")
        self.pool_p_vel0 = _stack("p_vel0")
        self.pool_p_speed = _stack("p_speed")
        self.pool_p_dwell = _stack("p_dwell")
        self.pool_p_phase = _stack("p_phase")
        self.pool_p_radius = _stack("p_radius")

    def refresh_pool_slice(self, count: int = 512) -> None:
        """训练期间增量刷新部分场景池，持续注入新随机布局防止过拟合。"""
        idxs = self.rng.integers(0, self.pool_size, size=count)
        scenes = [self._sample_single_scene() for _ in range(count)]
        idx_t = torch.from_numpy(idxs).to(device=self.device, dtype=torch.int64)

        def _assign(dst: torch.Tensor, key: str, dtype: torch.dtype = torch.float32) -> None:
            dst[idx_t] = torch.from_numpy(np.stack([s[key] for s in scenes], axis=0)).to(device=self.device, dtype=dtype)

        _assign(self.pool_pose, "pose")
        _assign(self.pool_vel, "vel")
        _assign(self.pool_boxes, "boxes")
        _assign(self.pool_paths, "path")
        _assign(self.pool_cum_rem, "cum_rem")
        _assign(self.pool_p_active, "p_active", torch.bool)
        _assign(self.pool_p_pp, "p_pp", torch.bool)
        _assign(self.pool_p_start, "p_start")
        _assign(self.pool_p_end, "p_end")
        _assign(self.pool_p_vel0, "p_vel0")
        _assign(self.pool_p_speed, "p_speed")
        _assign(self.pool_p_dwell, "p_dwell")
        _assign(self.pool_p_phase, "p_phase")
        _assign(self.pool_p_radius, "p_radius")

    def _compute_path_remaining_dist(self) -> torch.Tensor:
        """向量化计算每个环境当前位姿沿参考路径到终点的剩余弧长。"""
        px = self.pose[:, 0:1]
        py = self.pose[:, 1:2]
        a = self.paths[:, :-1, :]  # [B, P-1, 2]
        b = self.paths[:, 1:, :]
        ab = b - a
        ab2 = torch.clamp(torch.sum(ab * ab, dim=-1), min=1e-9)
        ap_x = px - a[:, :, 0]
        ap_y = py - a[:, :, 1]
        t = torch.clamp((ap_x * ab[:, :, 0] + ap_y * ab[:, :, 1]) / ab2, 0.0, 1.0)
        proj_x = a[:, :, 0] + t * ab[:, :, 0]
        proj_y = a[:, :, 1] + t * ab[:, :, 1]
        d_seg = torch.hypot(px - proj_x, py - proj_y)
        best_seg = torch.argmin(d_seg, dim=1)  # [B]
        idx_b = torch.arange(self.num_envs, device=self.device)
        t_best = t[idx_b, best_seg]
        seg_len = torch.sqrt(ab2[idx_b, best_seg])
        s_rem = self.cum_rem[idx_b, best_seg + 1] + (1.0 - t_best) * seg_len
        return s_rem

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        """在 GPU 上并行重置指定环境子集。"""
        n = int(env_ids.numel())
        if n == 0:
            return
        if self.eval_mode:
            pick = env_ids % self.pool_size
        else:
            pick = torch.randint(0, self.pool_size, (n,), generator=self.torch_gen, device=self.device)

        self.pose[env_ids] = self.pool_pose[pick]
        self.vel[env_ids] = self.pool_vel[pick]
        self.prev_vel[env_ids] = self.pool_vel[pick]
        self.boxes[env_ids] = self.pool_boxes[pick]
        self.paths[env_ids] = self.pool_paths[pick]
        self.cum_rem[env_ids] = self.pool_cum_rem[pick]
        self.ped_active[env_ids] = self.pool_p_active[pick]
        self.ped_mode_pp[env_ids] = self.pool_p_pp[pick]
        self.ped_start[env_ids] = self.pool_p_start[pick]
        self.ped_end[env_ids] = self.pool_p_end[pick]
        self.ped_vel0[env_ids] = self.pool_p_vel0[pick]
        self.ped_speed[env_ids] = self.pool_p_speed[pick]
        self.ped_dwell[env_ids] = self.pool_p_dwell[pick]
        self.ped_phase[env_ids] = self.pool_p_phase[pick]
        self.ped_radius[env_ids] = self.pool_p_radius[pick]

        self.step_count[env_ids] = 0
        self.sim_time[env_ids] = 0.0
        self.ep_return[env_ids] = 0.0
        self.ep_len[env_ids] = 0
        self.ep_min_clr[env_ids] = 10.0

        s_rem_all = self._compute_path_remaining_dist()
        self.prev_s_rem[env_ids] = s_rem_all[env_ids]
        goal = self.paths[:, -1, :]
        g_dist = torch.hypot(goal[:, 0] - self.pose[:, 0], goal[:, 1] - self.pose[:, 1])
        self.prev_goal_dist[env_ids] = g_dist[env_ids]

    @staticmethod
    def _reflect_1d_torch(
        pos0: torch.Tensor,
        vel: torch.Tensor,
        t: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        span = hi - lo
        safe_span = torch.clamp(span, min=1e-6)
        period = 2.0 * safe_span
        rel = (pos0 - lo) + vel * t
        mod = torch.remainder(rel, period)
        forward = mod <= safe_span
        p_out = torch.where(forward, lo + mod, hi - (mod - safe_span))
        v_abs = torch.abs(vel)
        v_out = torch.where(forward, v_abs, -v_abs)
        still = (span <= 1e-6) | (v_abs <= 1e-9)
        p_out = torch.where(still, torch.clamp(pos0, lo, hi), p_out)
        v_out = torch.where(still, torch.zeros_like(vel), v_out)
        return p_out, v_out

    def _dynamic_states(self, t_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算当前时刻全部动态行人的 (px, py, vx, vy)，严格对齐 dynamic_obstacles.py。"""
        tau = t_vec[:, None] + self.ped_phase  # [B, M]
        sx, sy = self.ped_start[:, :, 0], self.ped_start[:, :, 1]
        ex, ey = self.ped_end[:, :, 0], self.ped_end[:, :, 1]
        rad = self.ped_radius

        # 1) constant_velocity 弹性反弹
        lo_x = PED_BOUNDS[0] + rad
        hi_x = PED_BOUNDS[1] - rad
        lo_y = PED_BOUNDS[2] + rad
        hi_y = PED_BOUNDS[3] - rad
        cv_x, cv_vx = self._reflect_1d_torch(sx, self.ped_vel0[:, :, 0], tau, lo_x, hi_x)
        cv_y, cv_vy = self._reflect_1d_torch(sy, self.ped_vel0[:, :, 1], tau, lo_y, hi_y)

        # 2) ping_pong 往返 + 端点停留
        dx = ex - sx
        dy = ey - sy
        dist = torch.hypot(dx, dy)
        spd = self.ped_speed
        moving = (dist > 1e-6) & (spd > 1e-9)
        safe_d = torch.clamp(dist, min=1e-6)
        safe_spd = torch.clamp(spd, min=1e-6)
        ux = dx / safe_d
        uy = dy / safe_d
        leg = safe_d / safe_spd
        half_p = leg + self.ped_dwell
        period = torch.clamp(2.0 * half_p, min=1e-6)
        phase = torch.remainder(tau, period)

        fwd = phase < leg
        dw1 = (~fwd) & (phase < half_p)
        b_ph = phase - half_p
        bwd = (phase >= half_p) & (b_ph < leg)

        frac_f = torch.clamp(phase / torch.clamp(leg, min=1e-6), 0.0, 1.0)
        frac_b = torch.clamp(b_ph / torch.clamp(leg, min=1e-6), 0.0, 1.0)
        pp_x = torch.where(fwd, sx + dx * frac_f, torch.where(dw1, ex, torch.where(bwd, ex - dx * frac_b, sx)))
        pp_y = torch.where(fwd, sy + dy * frac_f, torch.where(dw1, ey, torch.where(bwd, ey - dy * frac_b, sy)))
        pp_vx = torch.where(fwd, ux * spd, torch.where(bwd, -ux * spd, torch.zeros_like(spd)))
        pp_vy = torch.where(fwd, uy * spd, torch.where(bwd, -uy * spd, torch.zeros_like(spd)))

        pp_x = torch.where(moving, pp_x, sx)
        pp_y = torch.where(moving, pp_y, sy)
        pp_vx = torch.where(moving, pp_vx, torch.zeros_like(spd))
        pp_vy = torch.where(moving, pp_vy, torch.zeros_like(spd))

        px = torch.where(self.ped_mode_pp, pp_x, cv_x)
        py = torch.where(self.ped_mode_pp, pp_y, cv_y)
        vx = torch.where(self.ped_mode_pp, pp_vx, cv_vx)
        vy = torch.where(self.ped_mode_pp, pp_vy, cv_vy)

        # 未激活槽位放在远处并归零速度
        px = torch.where(self.ped_active, px, torch.full_like(px, 100.0))
        py = torch.where(self.ped_active, py, torch.full_like(py, 100.0))
        vx = torch.where(self.ped_active, vx, torch.zeros_like(vx))
        vy = torch.where(self.ped_active, vy, torch.zeros_like(vy))
        return px, py, vx, vy

    def _compute_clearances(
        self,
        ped_x: torch.Tensor,
        ped_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (static_clr, dyn_clr, total_clr)，均为机器人圆盘表面净距。"""
        rx = self.pose[:, 0:1]
        ry = self.pose[:, 1:2]
        # 静态 AABB 盒净距 [B, 12]
        dx = torch.clamp(torch.maximum(self.boxes[:, :, 0] - rx, rx - self.boxes[:, :, 1]), min=0.0)
        dy = torch.clamp(torch.maximum(self.boxes[:, :, 2] - ry, ry - self.boxes[:, :, 3]), min=0.0)
        static_clr = torch.min(torch.hypot(dx, dy), dim=1).values - ROBOT_RADIUS

        # 动态行人圆净距 [B, 4]
        d_ped = torch.hypot(ped_x - rx, ped_y - ry) - self.ped_radius - ROBOT_RADIUS
        d_ped = torch.where(self.ped_active, d_ped, torch.full_like(d_ped, 100.0))
        dyn_clr = torch.min(d_ped, dim=1).values
        return static_clr, dyn_clr, torch.minimum(static_clr, dyn_clr)

    def _compute_lidar(
        self,
        ped_x: torch.Tensor,
        ped_y: torch.Tensor,
    ) -> torch.Tensor:
        """GPU 批量 36 线激光求交 [B, 36]（公式与 rl_ppo_policy._compute_lidar_np 一致）。"""
        rx = self.pose[:, 0]  # [B]
        ry = self.pose[:, 1]
        yaw = self.pose[:, 2]
        c_y = torch.cos(yaw)[:, None]  # [B, 1]
        s_y = torch.sin(yaw)[:, None]
        dx = c_y * self.ray_cos[None, :] - s_y * self.ray_sin[None, :]  # [B, R]
        dy = s_y * self.ray_cos[None, :] + c_y * self.ray_sin[None, :]

        max_r = float(MAX_LIDAR_RANGE)
        best = torch.full((self.num_envs, N_RAYS), max_r, device=self.device, dtype=torch.float32)

        # 1) 射线 vs AABB [B, R, M_BOX]
        eps = 1e-7
        safe_dx = torch.where(torch.abs(dx) > eps, dx, torch.ones_like(dx))
        safe_dy = torch.where(torch.abs(dy) > eps, dy, torch.ones_like(dy))
        inv_dx = (1.0 / safe_dx)[:, :, None]
        inv_dy = (1.0 / safe_dy)[:, :, None]
        par_x = (torch.abs(dx) <= eps)[:, :, None]
        par_y = (torch.abs(dy) <= eps)[:, :, None]

        bx0 = (self.boxes[:, :, 0] - rx[:, None])[:, None, :]  # [B, 1, M_BOX]
        bx1 = (self.boxes[:, :, 1] - rx[:, None])[:, None, :]
        by0 = (self.boxes[:, :, 2] - ry[:, None])[:, None, :]
        by1 = (self.boxes[:, :, 3] - ry[:, None])[:, None, :]

        in_x = (bx0 <= 0.0) & (bx1 >= 0.0)
        tx1 = bx0 * inv_dx
        tx2 = bx1 * inv_dx
        txmin = torch.where(par_x, torch.where(in_x, -1e9, 1e9), torch.minimum(tx1, tx2))
        txmax = torch.where(par_x, torch.where(in_x, 1e9, -1e9), torch.maximum(tx1, tx2))

        in_y = (by0 <= 0.0) & (by1 >= 0.0)
        ty1 = by0 * inv_dy
        ty2 = by1 * inv_dy
        tymin = torch.where(par_y, torch.where(in_y, -1e9, 1e9), torch.minimum(ty1, ty2))
        tymax = torch.where(par_y, torch.where(in_y, 1e9, -1e9), torch.maximum(ty1, ty2))

        t_enter = torch.maximum(txmin, tymin)
        t_exit = torch.minimum(txmax, tymax)
        hit_b = (t_exit >= 0.0) & (t_enter <= t_exit)
        t_b = torch.where(t_enter >= 0.0, t_enter, torch.zeros_like(t_enter))
        t_b = torch.where(hit_b, t_b, torch.full_like(t_b, max_r))
        best = torch.minimum(best, torch.min(t_b, dim=2).values)

        # 2) 射线 vs 动态圆 [B, R, M_PED]
        cx = (ped_x - rx[:, None])[:, None, :]  # [B, 1, M_PED]
        cy = (ped_y - ry[:, None])[:, None, :]
        cr = self.ped_radius[:, None, :]
        proj = cx * dx[:, :, None] + cy * dy[:, :, None]
        c_sq = cx * cx + cy * cy
        r_sq = cr * cr
        perp_sq = c_sq - proj * proj
        inside = c_sq <= r_sq
        disc = r_sq - perp_sq
        valid = self.ped_active[:, None, :] & (disc >= 0.0) & ((proj >= 0.0) | inside)
        t_c = torch.where(inside, torch.zeros_like(proj), proj - torch.sqrt(torch.clamp(disc, min=0.0)))
        t_c = torch.where(valid & (t_c >= 0.0), t_c, torch.full_like(t_c, max_r))
        best = torch.minimum(best, torch.min(t_c, dim=2).values)

        return torch.clamp(best, 0.0, max_r)

    def get_observations(self) -> torch.Tensor:
        """返回全部 B 个环境的 64 维因果观测张量 [B, 64]。"""
        ped_x, ped_y, ped_vx, ped_vy = self._dynamic_states(self.sim_time)
        lidar = self._compute_lidar(ped_x, ped_y)
        if self.obs_noise and not self.eval_mode:
            lidar = torch.clamp(
                lidar + torch.randn(lidar.shape, generator=self.torch_gen, device=self.device) * 0.015,
                0.0,
                MAX_LIDAR_RANGE,
            )

        b = self.num_envs
        obs = torch.zeros((b, OBS_DIM), device=self.device, dtype=torch.float32)
        obs[:, :N_RAYS] = lidar / float(MAX_LIDAR_RANGE)

        rx = self.pose[:, 0]
        ry = self.pose[:, 1]
        yaw = self.pose[:, 2]
        idx_b = torch.arange(b, device=self.device)

        # 路径前瞻目标选取（与 _select_path_targets 完全一致）
        d_wp = torch.hypot(self.paths[:, :, 0] - rx[:, None], self.paths[:, :, 1] - ry[:, None])  # [B, P]
        nearest_idx = torch.argmin(d_wp, dim=1)  # [B]
        wp_ids = torch.arange(MAX_PATH_PTS, device=self.device)[None, :]
        after_mask = wp_ids >= nearest_idx[:, None]

        near_mask = after_mask & (d_wp >= float(LOOKAHEAD_NEAR))
        has_near = torch.any(near_mask, dim=1)
        near_first = torch.argmax(near_mask.to(torch.int64), dim=1)
        near_idx = torch.where(has_near, near_first, torch.full_like(near_first, MAX_PATH_PTS - 1))

        far_mask = after_mask & (d_wp >= float(LOOKAHEAD_FAR))
        has_far = torch.any(far_mask, dim=1)
        far_first = torch.argmax(far_mask.to(torch.int64), dim=1)
        far_idx = torch.where(has_far, far_first, torch.full_like(far_first, MAX_PATH_PTS - 1))

        near_pt = self.paths[idx_b, near_idx]
        far_pt = self.paths[idx_b, far_idx]
        goal_pt = self.paths[:, -1, :]

        dx_n, dy_n = near_pt[:, 0] - rx, near_pt[:, 1] - ry
        dist_n = torch.hypot(dx_n, dy_n)
        ang_n = torch.atan2(dy_n, dx_n) - yaw
        obs[:, 36] = torch.sin(ang_n)
        obs[:, 37] = torch.cos(ang_n)
        obs[:, 38] = torch.clamp(dist_n, max=NEAR_DIST_SCALE) / NEAR_DIST_SCALE

        ang_f = torch.atan2(far_pt[:, 1] - ry, far_pt[:, 0] - rx) - yaw
        obs[:, 39] = torch.sin(ang_f)
        obs[:, 40] = torch.cos(ang_f)

        dx_g, dy_g = goal_pt[:, 0] - rx, goal_pt[:, 1] - ry
        dist_g = torch.hypot(dx_g, dy_g)
        ang_g = torch.atan2(dy_g, dx_g) - yaw
        obs[:, 41] = torch.sin(ang_g)
        obs[:, 42] = torch.cos(ang_g)
        obs[:, 43] = torch.clamp(dist_g, max=GOAL_DIST_SCALE) / GOAL_DIST_SCALE

        # 最近 3 名动态行人（按表面净距升序，车体坐标系）
        wx = ped_x - rx[:, None]
        wy = ped_y - ry[:, None]
        c_dist = torch.hypot(wx, wy)
        s_dist = c_dist - self.ped_radius - ROBOT_RADIUS
        valid_p = self.ped_active & (c_dist <= float(PED_SENSOR_RANGE))
        sort_key = torch.where(valid_p, s_dist, torch.full_like(s_dist, 1e6))
        order = torch.argsort(sort_key, dim=1)[:, :K_NEAREST_PEDS]  # [B, 3]

        c_y = torch.cos(yaw)
        s_y = torch.sin(yaw)
        g_wx = torch.gather(wx, 1, order)
        g_wy = torch.gather(wy, 1, order)
        g_vx = torch.gather(ped_vx, 1, order)
        g_vy = torch.gather(ped_vy, 1, order)
        if self.obs_noise and not self.eval_mode:
            g_vx = g_vx + torch.randn(g_vx.shape, generator=self.torch_gen, device=self.device) * 0.02
            g_vy = g_vy + torch.randn(g_vy.shape, generator=self.torch_gen, device=self.device) * 0.02
        g_r = torch.gather(self.ped_radius, 1, order)
        g_sd = torch.gather(s_dist, 1, order)
        g_ok = torch.gather(valid_p, 1, order)

        px_r = c_y[:, None] * g_wx + s_y[:, None] * g_wy
        py_r = -s_y[:, None] * g_wx + c_y[:, None] * g_wy
        pvx_r = c_y[:, None] * g_vx + s_y[:, None] * g_vy
        pvy_r = -s_y[:, None] * g_vx + c_y[:, None] * g_vy

        ped_feats = torch.stack(
            [
                torch.clamp(px_r / float(PED_SENSOR_RANGE), -1.0, 1.0),
                torch.clamp(py_r / float(PED_SENSOR_RANGE), -1.0, 1.0),
                torch.clamp(pvx_r / float(PED_VEL_SCALE), -1.5, 1.5),
                torch.clamp(pvy_r / float(PED_VEL_SCALE), -1.5, 1.5),
                torch.clamp(g_r / float(PED_RADIUS_SCALE), 0.0, 1.0),
                torch.clamp(1.0 - torch.clamp(g_sd, min=0.0) / float(PED_SENSOR_RANGE), 0.0, 1.0),
            ],
            dim=-1,
        )  # [B, 3, 6]
        ped_feats = torch.where(g_ok[:, :, None], ped_feats, torch.zeros_like(ped_feats))
        obs[:, 44:62] = ped_feats.reshape(b, K_NEAREST_PEDS * 6)

        obs[:, 62] = torch.clamp(self.vel[:, 0] / float(V_MAX), 0.0, 1.0)
        obs[:, 63] = torch.clamp(self.vel[:, 1] / float(W_MAX), -1.0, 1.0)
        return obs

    def step(self, raw_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """并行推进所有环境 1 步（dt=0.10 s），返回 (next_obs, reward, terminated, truncated, info)。"""
        # 1) tanh 映射到差速轮物理速度空间 + 严格加减速度限幅（与 benchmark_mppi_v3._step_diff_drive 一致）
        a_tanh = torch.tanh(torch.clamp(raw_action, -12.0, 12.0))
        cmd_v = float(V_MIN) + 0.5 * (a_tanh[:, 0] + 1.0) * float(V_MAX - V_MIN)
        cmd_w = a_tanh[:, 1] * float(W_MAX)
        cmd_v = torch.clamp(cmd_v, float(V_MIN), float(V_MAX))
        cmd_w = torch.clamp(cmd_w, -float(W_MAX), float(W_MAX))

        cur_v = self.vel[:, 0]
        cur_w = self.vel[:, 1]
        next_v = torch.clamp(cmd_v, cur_v - float(MAX_DECEL_V * self.dt), cur_v + float(MAX_ACCEL_V * self.dt))
        next_w = torch.clamp(cmd_w, cur_w - float(MAX_ACCEL_W * self.dt), cur_w + float(MAX_ACCEL_W * self.dt))

        # 2) 精确圆弧积分推进位姿
        x = self.pose[:, 0]
        y = self.pose[:, 1]
        yaw = self.pose[:, 2]
        small = torch.abs(next_w) < 1e-5
        safe_w = torch.where(small, torch.ones_like(next_w), next_w)
        r = next_v / safe_w
        nyaw = yaw + next_w * self.dt
        nx_lin = x + next_v * torch.cos(yaw) * self.dt
        ny_lin = y + next_v * torch.sin(yaw) * self.dt
        nx_arc = x + r * (torch.sin(nyaw) - torch.sin(yaw))
        ny_arc = y + r * (torch.cos(yaw) - torch.cos(nyaw))

        self.pose[:, 0] = torch.where(small, nx_lin, nx_arc)
        self.pose[:, 1] = torch.where(small, ny_lin, ny_arc)
        self.pose[:, 2] = torch.atan2(torch.sin(nyaw), torch.cos(nyaw))
        self.prev_vel[:, 0] = cur_v
        self.prev_vel[:, 1] = cur_w
        self.vel[:, 0] = next_v
        self.vel[:, 1] = next_w

        self.step_count += 1
        self.sim_time += self.dt

        # 3) 计算推进后的净距、碰撞、到点与路径进度
        ped_x, ped_y, _, _ = self._dynamic_states(self.sim_time)
        static_clr, dyn_clr, total_clr = self._compute_clearances(ped_x, ped_y)
        self.ep_min_clr = torch.minimum(self.ep_min_clr, total_clr)

        goal = self.paths[:, -1, :]
        goal_dist = torch.hypot(goal[:, 0] - self.pose[:, 0], goal[:, 1] - self.pose[:, 1])
        s_rem = self._compute_path_remaining_dist()
        progress = self.prev_s_rem - s_rem
        self.prev_s_rem = s_rem
        self.prev_goal_dist = goal_dist

        collided = total_clr <= 0.0
        reached = (~collided) & (goal_dist <= float(GOAL_TOL))
        timeout = (~collided) & (~reached) & (self.step_count >= self.max_steps)
        terminated = collided | reached
        truncated = timeout
        done = terminated | truncated

        # 4) 奖励函数：密集路径进度 + 强碰撞惩罚 + 分层动态/静态安全裕度 + 平滑性 + 到点奖金
        reward = 3.6 * progress - 0.035

        # 静态安全缓冲（<= 0.22 m 温和排斥，保证 1.19 m 家具通道仍可顺畅穿过）
        st_pen = torch.clamp((0.22 - static_clr) / 0.22, 0.0, 1.0)
        st_hard = torch.clamp((0.10 - static_clr) / 0.10, 0.0, 1.0)
        reward -= 0.45 * st_pen + 0.90 * st_hard

        # 动态行人安全缓冲（<= 0.46 m 提前主动绕让，杜绝贴脸擦碰）
        dy_pen = torch.clamp((0.46 - dyn_clr) / 0.46, 0.0, 1.0)
        dy_hard = torch.clamp((0.16 - dyn_clr) / 0.16, 0.0, 1.0)
        reward -= 0.75 * dy_pen + 1.60 * dy_hard

        # 控制平滑度正则（抑止高频左右摆动）
        dv_n = (next_v - cur_v) / float(V_MAX)
        dw_n = (next_w - cur_w) / float(W_MAX)
        w_n = next_w / float(W_MAX)
        reward -= 0.025 * (dv_n * dv_n) + 0.06 * (dw_n * dw_n) + 0.008 * (w_n * w_n)

        # 终止奖励
        reward = torch.where(reached, reward + 28.0, reward)
        reward = torch.where(collided, reward - 42.0, reward)

        self.ep_return += reward
        self.ep_len += 1

        # 5) 记录本步已结束回合的真实统计并自动重置
        finished_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        info: dict[str, Any] = {
            "done_count": int(finished_ids.numel()),
            "safe_reached": 0,
            "collided": 0,
            "timeout": 0,
            "mean_return": 0.0,
            "mean_ep_len": 0.0,
            "mean_min_clr": 0.0,
        }
        if finished_ids.numel() > 0:
            self.last_done_return[finished_ids] = self.ep_return[finished_ids]
            self.last_done_len[finished_ids] = self.ep_len[finished_ids]
            self.last_done_min_clr[finished_ids] = self.ep_min_clr[finished_ids]
            self.last_done_reached[finished_ids] = reached[finished_ids]
            self.last_done_collided[finished_ids] = collided[finished_ids]
            self.last_done_timeout[finished_ids] = timeout[finished_ids]
            info["safe_reached"] = int(torch.sum(reached[finished_ids]).item())
            info["collided"] = int(torch.sum(collided[finished_ids]).item())
            info["timeout"] = int(torch.sum(timeout[finished_ids]).item())
            info["mean_return"] = float(torch.mean(self.ep_return[finished_ids]).item())
            info["mean_ep_len"] = float(torch.mean(self.ep_len[finished_ids].float()).item())
            info["mean_min_clr"] = float(torch.mean(self.ep_min_clr[finished_ids]).item())
            self.reset_envs(finished_ids)

        next_obs = self.get_observations()
        return next_obs, reward, terminated, truncated, info
