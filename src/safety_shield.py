"""v5 工业级轻量纯 NumPy 安全护盾（2D CBF / 前向 TTC 速度过滤器）。

核心特性：
1. 零重依赖：仅依赖 Python 标准库与 NumPy，可嵌入离线 CI 与实时控制环（单拍 < 0.1 ms）；
2. 零未来作弊：对动态行人仅使用瞬时观测速度 (vx, vy) 做因果恒速外推；
3. 双重安全屏障：
   - 瞬时 2D 控制屏障函数（Control Barrier Function, CBF）：检验 `h_dot + alpha * h >= 0`；
   - 前向精确圆弧 TTC / 预测最小净距检验：在 `[dt, ttc_horizon_s]` 内预测静态与动态表面净距；
4. 最小介入原则：仅当 CBF 被违反或预测净距低于安全阈值 / TTC 低于阈值时介入，
   在当前加减速度可达域内求解最小偏差安全投影（QP 风格离散搜索），否则原样放行并精确统计介入率。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from rl_ppo_policy import (
    DT,
    GOAL_TOL,
    MAX_ACCEL_V,
    MAX_ACCEL_W,
    MAX_DECEL_V,
    ROBOT_RADIUS,
    V_MAX,
    V_MIN,
    W_MAX,
    _clamp,
    _is_finite_seq,
    _parse_obstacles_np,
    _wrap_angle,
)


@dataclass(frozen=True)
class SafetyShieldConfig:
    """2D CBF / TTC 安全护盾参数（默认严格对齐差速轮运动学边界）。"""

    v_min: float = V_MIN
    v_max: float = V_MAX
    w_max: float = W_MAX
    max_accel_v: float = MAX_ACCEL_V
    max_decel_v: float = MAX_DECEL_V
    max_accel_w: float = MAX_ACCEL_W
    dt: float = DT
    robot_radius: float = ROBOT_RADIUS
    goal_tolerance: float = GOAL_TOL

    # 安全净距与屏障参数
    d_safe_static: float = 0.08
    d_safe_dynamic: float = 0.18
    d_emergency: float = 0.05
    cbf_alpha: float = 1.60
    ttc_horizon_s: float = 1.20
    ttc_threshold_s: float = 0.85
    static_horizon_s: float = 0.70
    braking_margin_m: float = 0.03
    sensor_range_m: float = 3.20

    # 离散 CBF-QP 候选动作采样参数
    num_candidate_w: int = 11
    speed_scales: tuple[float, ...] = (1.0, 0.75, 0.50, 0.25, 0.0)
    steer_deviation_weight: float = 0.35
    intervene_eps: float = 1e-4


def _validate_shield_config(cfg: SafetyShieldConfig) -> None:
    """严格校验安全护盾配置合法性，杜绝 NaN/Inf 或非法阈值。"""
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
        cfg.d_safe_static,
        cfg.d_safe_dynamic,
        cfg.d_emergency,
        cfg.cbf_alpha,
        cfg.ttc_horizon_s,
        cfg.ttc_threshold_s,
        cfg.static_horizon_s,
        cfg.braking_margin_m,
        cfg.sensor_range_m,
        cfg.steer_deviation_weight,
        cfg.intervene_eps,
    )
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in nums):
        raise ValueError("SafetyShieldConfig 数值参数必须为有限实数")
    if cfg.v_max <= 0.0 or cfg.v_min > cfg.v_max:
        raise ValueError("SafetyShieldConfig 线速度范围非法")
    if cfg.w_max <= 0.0 or cfg.dt <= 0.0:
        raise ValueError("SafetyShieldConfig.w_max 与 dt 必须大于 0")
    if cfg.max_accel_v <= 0.0 or cfg.max_decel_v <= 0.0 or cfg.max_accel_w <= 0.0:
        raise ValueError("SafetyShieldConfig 加减速度上限必须大于 0")
    if cfg.robot_radius < 0.0 or cfg.goal_tolerance < 0.0:
        raise ValueError("SafetyShieldConfig 机器人半径与目标容差不能为负")
    if cfg.d_safe_static < 0.0 or cfg.d_safe_dynamic < 0.0 or cfg.d_emergency < 0.0:
        raise ValueError("SafetyShieldConfig 安全净距阈值不能为负")
    if cfg.cbf_alpha <= 0.0:
        raise ValueError("SafetyShieldConfig.cbf_alpha 必须大于 0")
    if cfg.ttc_horizon_s <= 0.0 or cfg.static_horizon_s <= 0.0 or cfg.ttc_threshold_s < 0.0:
        raise ValueError("SafetyShieldConfig 预测时域参数非法")
    if cfg.ttc_threshold_s > cfg.ttc_horizon_s:
        raise ValueError("SafetyShieldConfig.ttc_threshold_s 不能大于 ttc_horizon_s")
    if cfg.braking_margin_m < 0.0 or cfg.sensor_range_m <= 0.0:
        raise ValueError("SafetyShieldConfig 制动裕度或感知范围非法")
    if not isinstance(cfg.num_candidate_w, int) or isinstance(cfg.num_candidate_w, bool) or cfg.num_candidate_w < 3:
        raise ValueError("SafetyShieldConfig.num_candidate_w 必须为 >= 3 的整数")
    if not cfg.speed_scales or not all(
        isinstance(s, (int, float)) and not isinstance(s, bool) and 0.0 <= float(s) <= 1.0
        for s in cfg.speed_scales
    ):
        raise ValueError("SafetyShieldConfig.speed_scales 必须为非空且元素均在 [0, 1] 内")
    if cfg.steer_deviation_weight < 0.0 or cfg.intervene_eps < 0.0:
        raise ValueError("SafetyShieldConfig 权重或容差不能为负")


def _compute_cbf_margins_np(
    x: float,
    y: float,
    yaw: float,
    v: float,
    boxes: np.ndarray,
    circles: np.ndarray,
    cfg: SafetyShieldConfig,
) -> float:
    """计算当前速度 v 下对全部近场静态/动态障碍的最小 CBF 条件值（h_dot + alpha * h）。"""
    best = math.inf
    ux = math.cos(yaw)
    uy = math.sin(yaw)
    rx_v = v * ux
    ry_v = v * uy
    r_bot = cfg.robot_radius

    if boxes.shape[0] > 0:
        cx = np.clip(x, boxes[:, 0], boxes[:, 1])
        cy = np.clip(y, boxes[:, 2], boxes[:, 3])
        dx = cx - x
        dy = cy - y
        dist_c = np.hypot(dx, dy)
        near = dist_c <= cfg.sensor_range_m + r_bot
        if np.any(near):
            dx_n = dx[near]
            dy_n = dy[near]
            d_n = dist_c[near]
            d_surf = d_n - r_bot
            # 若已在盒内（d_n == 0），CBF 直接视为严重违反
            safe_d = np.where(d_n > 1e-6, d_n, 1.0)
            nx = np.where(d_n > 1e-6, dx_n / safe_d, ux)
            ny = np.where(d_n > 1e-6, dy_n / safe_d, uy)
            approach = rx_v * nx + ry_v * ny  # > 0 表示逼近障碍
            h = d_surf - cfg.d_safe_static
            cbf = -approach + cfg.cbf_alpha * h
            # 仅当正在逼近或已经低于安全净距时约束生效，避免贴墙平行行驶误刹车
            active = (approach > 1e-4) | (h < 0.0)
            if np.any(active):
                best = min(best, float(np.min(cbf[active])))

    if circles.shape[0] > 0:
        dx = circles[:, 0] - x
        dy = circles[:, 1] - y
        dist_c = np.hypot(dx, dy)
        rad = circles[:, 2]
        near = dist_c <= cfg.sensor_range_m + rad + r_bot
        if np.any(near):
            dx_n = dx[near]
            dy_n = dy[near]
            d_n = dist_c[near]
            r_n = rad[near]
            vx_n = circles[near, 3]
            vy_n = circles[near, 4]
            is_dyn = circles[near, 5] > 0.5
            d_surf = d_n - r_n - r_bot
            safe_d = np.where(d_n > 1e-6, d_n, 1.0)
            nx = np.where(d_n > 1e-6, dx_n / safe_d, ux)
            ny = np.where(d_n > 1e-6, dy_n / safe_d, uy)
            rel_vx = rx_v - vx_n
            rel_vy = ry_v - vy_n
            approach = rel_vx * nx + rel_vy * ny
            d_safe = np.where(is_dyn, cfg.d_safe_dynamic, cfg.d_safe_static)
            h = d_surf - d_safe
            # 动态行人若在前方且逼近，额外考虑相对制动缓冲避免高速迎面擦碰
            brake_extra = np.where(
                is_dyn & (approach > 0.0),
                np.minimum(0.18, 0.5 * (approach * approach) / max(cfg.max_decel_v, 1e-3)),
                0.0,
            )
            cbf = -approach + cfg.cbf_alpha * (h - brake_extra)
            active = (approach > 1e-4) | (h < 0.0)
            if np.any(active):
                best = min(best, float(np.min(cbf[active])))

    return best


def _eval_candidates_rollout_np(
    x0: float,
    y0: float,
    yaw0: float,
    cand_v: np.ndarray,
    cand_w: np.ndarray,
    boxes: np.ndarray,
    circles: np.ndarray,
    cfg: SafetyShieldConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """向量化精确圆弧前向推演候选动作集，返回 (min_static, min_dyn, ttc_s, unsafe_mask)。"""
    n_c = cand_v.shape[0]
    horizon_n = max(1, int(round(cfg.ttc_horizon_s / cfg.dt)))
    static_n = max(1, min(horizon_n, int(round(cfg.static_horizon_s / cfg.dt))))
    dt = np.float32(cfg.dt)
    r_bot = np.float32(cfg.robot_radius)

    t_steps = (np.arange(1, horizon_n + 1, dtype=np.float32) * dt)  # [H]
    v = cand_v.astype(np.float32)[:, None]  # [C, 1]
    w = cand_w.astype(np.float32)[:, None]  # [C, 1]
    t = t_steps[None, :]  # [1, H]

    # 解析式恒速圆弧轨迹 [C, H]（避免逐步循环，极速纯 NumPy）
    small = np.abs(w) < np.float32(1e-5)
    safe_w = np.where(small, np.float32(1.0), w)
    yaw_t = np.float32(yaw0) + w * t
    c0 = np.float32(math.cos(yaw0))
    s0 = np.float32(math.sin(yaw0))
    px_lin = np.float32(x0) + v * c0 * t
    py_lin = np.float32(y0) + v * s0 * t
    rad_arc = v / safe_w
    px_arc = np.float32(x0) + rad_arc * (np.sin(yaw_t) - s0)
    py_arc = np.float32(y0) + rad_arc * (c0 - np.cos(yaw_t))
    px = np.where(small, px_lin, px_arc)  # [C, H]
    py = np.where(small, py_lin, py_arc)

    min_static = np.full(n_c, math.inf, dtype=np.float32)
    min_dyn = np.full(n_c, math.inf, dtype=np.float32)
    ttc = np.full(n_c, math.inf, dtype=np.float32)
    unsafe = np.zeros(n_c, dtype=bool)
    d_emerg = np.float32(cfg.d_emergency)
    d_st_safe = np.float32(cfg.d_safe_static)
    d_dy_safe = np.float32(cfg.d_safe_dynamic)

    # 1) 静态 AABB 盒净距检查 [C, static_n, M_box]
    if boxes.shape[0] > 0:
        px_s = px[:, :static_n, None]
        py_s = py[:, :static_n, None]
        dx = np.maximum(np.maximum(boxes[None, None, :, 0] - px_s, np.float32(0.0)), px_s - boxes[None, None, :, 1])
        dy = np.maximum(np.maximum(boxes[None, None, :, 2] - py_s, np.float32(0.0)), py_s - boxes[None, None, :, 3])
        d_box = np.hypot(dx, dy) - r_bot  # [C, static_n, M_box]
        d_box_t = np.min(d_box, axis=2)  # [C, static_n]
        min_st_box = np.min(d_box_t, axis=1)
        min_static = np.minimum(min_static, min_st_box)
        unsafe |= min_st_box < d_st_safe

        hit_mask = d_box_t <= d_emerg
        has_hit = np.any(hit_mask, axis=1)
        first_idx = np.argmax(hit_mask, axis=1)
        hit_t = np.where(has_hit, t_steps[first_idx], np.float32(math.inf))
        ttc = np.minimum(ttc, hit_t)

    # 2) 圆障碍（静态圆与动态行人因果恒速外推）
    if circles.shape[0] > 0:
        dyn_mask = circles[:, 5] > 0.5
        st_cir = circles[~dyn_mask]
        dy_cir = circles[dyn_mask]

        if st_cir.shape[0] > 0:
            px_s = px[:, :static_n, None]
            py_s = py[:, :static_n, None]
            dc = np.hypot(px_s - st_cir[None, None, :, 0], py_s - st_cir[None, None, :, 1])
            d_cir_t = np.min(dc - st_cir[None, None, :, 2] - r_bot, axis=2)
            min_st_c = np.min(d_cir_t, axis=1)
            min_static = np.minimum(min_static, min_st_c)
            unsafe |= min_st_c < d_st_safe

            hit_mask = d_cir_t <= d_emerg
            has_hit = np.any(hit_mask, axis=1)
            first_idx = np.argmax(hit_mask, axis=1)
            hit_t = np.where(has_hit, t_steps[first_idx], np.float32(math.inf))
            ttc = np.minimum(ttc, hit_t)

        if dy_cir.shape[0] > 0:
            # 因果恒速外推行人位置 [H, M_dyn]
            ox_t = dy_cir[None, :, 0] + dy_cir[None, :, 3] * t_steps[:, None]
            oy_t = dy_cir[None, :, 1] + dy_cir[None, :, 4] * t_steps[:, None]
            d_ped = np.hypot(px[:, :, None] - ox_t[None, :, :], py[:, :, None] - oy_t[None, :, :])
            d_ped_t = np.min(d_ped - dy_cir[None, :, 2] - r_bot, axis=2)  # [C, H]
            min_dy_c = np.min(d_ped_t, axis=1)
            min_dyn = np.minimum(min_dyn, min_dy_c)

            # 近程安全净距约束 + TTC 紧急碰撞窗口约束（避免远端 1.2s 误刹）
            near_n = max(1, min(horizon_n, int(round(cfg.ttc_threshold_s / cfg.dt))))
            min_dy_near = np.min(d_ped_t[:, :near_n], axis=1)
            unsafe |= (min_dy_near < d_dy_safe) | (min_dy_c < d_emerg)

            hit_mask = d_ped_t <= d_emerg
            has_hit = np.any(hit_mask, axis=1)
            first_idx = np.argmax(hit_mask, axis=1)
            hit_t = np.where(has_hit, t_steps[first_idx], np.float32(math.inf))
            ttc = np.minimum(ttc, hit_t)

    # TTC 低于阈值也强制触发护盾介入
    unsafe |= ttc <= np.float32(cfg.ttc_threshold_s)
    return min_static, min_dyn, ttc, unsafe


class SafetyShield:
    """包在策略外部的轻量纯 NumPy 2D CBF / 前向 TTC 安全速度过滤器。"""

    def __init__(self, config: SafetyShieldConfig | None = None) -> None:
        cfg = config if config is not None else SafetyShieldConfig()
        _validate_shield_config(cfg)
        self.cfg = cfg

        self.total_calls: int = 0
        self.intervened_calls: int = 0
        self.cbf_triggered_calls: int = 0
        self.ttc_triggered_calls: int = 0
        self.emergency_brake_calls: int = 0

        self.last_status: str = "IDLE"
        self.last_intervened: bool = False
        self.last_cbf_margin: float = math.inf
        self.last_ttc_s: float = math.inf
        self.last_min_pred_clearance: float = math.inf
        self.last_nominal_cmd: tuple[float, float] = (0.0, 0.0)
        self.last_safe_cmd: tuple[float, float] = (0.0, 0.0)

    @property
    def intervention_rate_pct(self) -> float:
        """精确护盾介入率（%）。"""
        return 100.0 * self.intervened_calls / max(1, self.total_calls)

    def reset(self) -> None:
        """清空统计计数与最近状态缓存。"""
        self.total_calls = 0
        self.intervened_calls = 0
        self.cbf_triggered_calls = 0
        self.ttc_triggered_calls = 0
        self.emergency_brake_calls = 0
        self.last_status = "IDLE"
        self.last_intervened = False
        self.last_cbf_margin = math.inf
        self.last_ttc_s = math.inf
        self.last_min_pred_clearance = math.inf
        self.last_nominal_cmd = (0.0, 0.0)
        self.last_safe_cmd = (0.0, 0.0)

    def get_stats(self) -> dict[str, Any]:
        """返回护盾介入统计摘要字典。"""
        return {
            "total_calls": self.total_calls,
            "intervened_calls": self.intervened_calls,
            "cbf_triggered_calls": self.cbf_triggered_calls,
            "ttc_triggered_calls": self.ttc_triggered_calls,
            "emergency_brake_calls": self.emergency_brake_calls,
            "intervention_rate_pct": round(self.intervention_rate_pct, 3),
        }

    def _clip_reachable(self, cur_v: float, cur_w: float, v: float, w: float) -> tuple[float, float]:
        cfg = self.cfg
        v_lo = max(cfg.v_min, cur_v - cfg.max_decel_v * cfg.dt)
        v_hi = min(cfg.v_max, cur_v + cfg.max_accel_v * cfg.dt)
        w_lo = max(-cfg.w_max, cur_w - cfg.max_accel_w * cfg.dt)
        w_hi = min(cfg.w_max, cur_w + cfg.max_accel_w * cfg.dt)
        return (_clamp(v, v_lo, v_hi), _clamp(w, w_lo, w_hi))

    def filter_cmd(
        self,
        pose: Any,
        vel: Any,
        nominal_cmd: Any,
        obstacles: Any = None,
    ) -> tuple[float, float]:
        """对标称指令执行 2D CBF / TTC 安全过滤，返回合法安全指令 (v, w)。"""
        cfg = self.cfg
        if not (_is_finite_seq(pose, 3) and _is_finite_seq(vel, 2) and _is_finite_seq(nominal_cmd, 2)):
            self.last_status = "INVALID_INPUT"
            self.last_intervened = False
            self.last_cbf_margin = math.nan
            self.last_ttc_s = math.nan
            self.last_min_pred_clearance = math.nan
            self.last_safe_cmd = (0.0, 0.0)
            return (0.0, 0.0)

        x, y, yaw = float(pose[0]), float(pose[1]), _wrap_angle(float(pose[2]))
        cur_v = _clamp(float(vel[0]), cfg.v_min, cfg.v_max)
        cur_w = _clamp(float(vel[1]), -cfg.w_max, cfg.w_max)
        v_nom, w_nom = self._clip_reachable(cur_v, cur_w, float(nominal_cmd[0]), float(nominal_cmd[1]))

        self.total_calls += 1
        self.last_nominal_cmd = (v_nom, w_nom)

        boxes, circles = _parse_obstacles_np(obstacles)
        if boxes.shape[0] == 0 and circles.shape[0] == 0:
            self.last_status = "PASS_CLEAR"
            self.last_intervened = False
            self.last_cbf_margin = math.inf
            self.last_ttc_s = math.inf
            self.last_min_pred_clearance = math.inf
            self.last_safe_cmd = (v_nom, w_nom)
            return (v_nom, w_nom)

        # 仅保留近场相关障碍，消除无关远墙开销
        if boxes.shape[0] > 0:
            dx = np.maximum(np.maximum(boxes[:, 0] - x, 0.0), x - boxes[:, 1])
            dy = np.maximum(np.maximum(boxes[:, 2] - y, 0.0), y - boxes[:, 3])
            boxes = boxes[np.hypot(dx, dy) <= cfg.sensor_range_m + cfg.robot_radius]
        if circles.shape[0] > 0:
            d_cir = np.hypot(circles[:, 0] - x, circles[:, 1] - y) - circles[:, 2]
            circles = circles[d_cir <= cfg.sensor_range_m + cfg.robot_radius + 0.5]

        if boxes.shape[0] == 0 and circles.shape[0] == 0:
            self.last_status = "PASS_CLEAR"
            self.last_intervened = False
            self.last_cbf_margin = math.inf
            self.last_ttc_s = math.inf
            self.last_min_pred_clearance = math.inf
            self.last_safe_cmd = (v_nom, w_nom)
            return (v_nom, w_nom)

        # 1) 检验标称指令的瞬时 2D CBF 与前向 TTC
        cbf_nom = _compute_cbf_margins_np(x, y, yaw, v_nom, boxes, circles, cfg)
        min_st_arr, min_dy_arr, ttc_arr, unsafe_arr = _eval_candidates_rollout_np(
            x,
            y,
            yaw,
            np.asarray([v_nom], dtype=np.float32),
            np.asarray([w_nom], dtype=np.float32),
            boxes,
            circles,
            cfg,
        )
        nom_min_st = float(min_st_arr[0])
        nom_min_dy = float(min_dy_arr[0])
        nom_min_clr = min(nom_min_st, nom_min_dy)
        nom_ttc = float(ttc_arr[0])
        cbf_bad = cbf_nom < 0.0
        ttc_bad = bool(unsafe_arr[0])

        self.last_cbf_margin = cbf_nom
        self.last_ttc_s = nom_ttc
        self.last_min_pred_clearance = nom_min_clr

        if not cbf_bad and not ttc_bad:
            self.last_status = "PASS_SAFE"
            self.last_intervened = False
            self.last_safe_cmd = (v_nom, w_nom)
            return (v_nom, w_nom)

        # 2) 安全阈值触发：在当前加减速度可达域内构建候选速度-角速度网格
        v_lo = max(cfg.v_min, cur_v - cfg.max_decel_v * cfg.dt)
        v_hi = min(cfg.v_max, cur_v + cfg.max_accel_v * cfg.dt)
        w_lo = max(-cfg.w_max, cur_w - cfg.max_accel_w * cfg.dt)
        w_hi = min(cfg.w_max, cur_w + cfg.max_accel_w * cfg.dt)

        w_grid = np.linspace(w_lo, w_hi, cfg.num_candidate_w, dtype=np.float32)
        w_vals = np.unique(np.concatenate([w_grid, np.asarray([w_nom], dtype=np.float32)]))
        v_list = [v_lo]
        for s in cfg.speed_scales:
            v_list.append(_clamp(v_nom * float(s), v_lo, v_hi))
        v_list.append(v_hi)
        v_vals = np.unique(np.asarray(v_list, dtype=np.float32))

        vv, ww = np.meshgrid(v_vals, w_vals, indexing="ij")
        cand_v = vv.reshape(-1)
        cand_w = ww.reshape(-1)

        c_st, c_dy, c_ttc, c_unsafe = _eval_candidates_rollout_np(
            x, y, yaw, cand_v, cand_w, boxes, circles, cfg
        )
        c_min = np.minimum(c_st, c_dy)

        # 计算候选动作与标称动作的 QP 偏差代价
        dv_n = (cand_v - np.float32(v_nom)) / np.float32(max(cfg.v_max, 1e-4))
        dw_n = (cand_w - np.float32(w_nom)) / np.float32(max(cfg.w_max, 1e-4))
        dev_cost = dv_n * dv_n + np.float32(cfg.steer_deviation_weight) * (dw_n * dw_n)

        safe_idx = np.nonzero(~c_unsafe)[0]
        chosen_status = "SHIELD_STEER_SLOW"
        is_emergency = False

        if safe_idx.size > 0:
            # 二次校验入选候选的瞬时 CBF 条件，优先选同时满足 CBF 的最小偏差解
            order = safe_idx[np.argsort(dev_cost[safe_idx])]
            best_i = int(order[0])
            for idx in order:
                v_c = float(cand_v[idx])
                if _compute_cbf_margins_np(x, y, yaw, v_c, boxes, circles, cfg) >= 0.0:
                    best_i = int(idx)
                    break
            v_out = float(cand_v[best_i])
            w_out = float(cand_w[best_i])
            pred_clr_out = float(c_min[best_i])
            ttc_out = float(c_ttc[best_i])
            if v_out <= v_lo + 1e-4 and v_out < v_nom - 0.05:
                chosen_status = "SHIELD_BRAKE"
        else:
            # 紧急兜底：若无动作可同时满足全部安全裕度，最大化预测最小净距并偏向紧急减速
            is_emergency = True
            v_norm = cand_v / np.float32(max(cfg.v_max, 1e-4))
            # 对紧急状况鼓励减速的同时保留转向逃脱能力（避免原地死撞迎面行人）
            util = (
                c_min
                + np.float32(0.08) * np.minimum(c_ttc, np.float32(cfg.ttc_horizon_s))
                - np.float32(0.06) * v_norm
                - np.float32(0.03) * (dw_n * dw_n)
            )
            best_i = int(np.argmax(util))
            v_out = float(cand_v[best_i])
            w_out = float(cand_w[best_i])
            pred_clr_out = float(c_min[best_i])
            ttc_out = float(c_ttc[best_i])
            chosen_status = "SHIELD_EMERGENCY"

        v_out, w_out = self._clip_reachable(cur_v, cur_w, v_out, w_out)
        if not (math.isfinite(v_out) and math.isfinite(w_out)):
            v_out, w_out = 0.0, 0.0
            chosen_status = "SHIELD_NAN_FALLBACK"
            is_emergency = True

        changed = (abs(v_out - v_nom) > cfg.intervene_eps) or (abs(w_out - w_nom) > cfg.intervene_eps)
        if changed:
            self.intervened_calls += 1
            if cbf_bad:
                self.cbf_triggered_calls += 1
            if ttc_bad:
                self.ttc_triggered_calls += 1
            if is_emergency:
                self.emergency_brake_calls += 1
            self.last_status = chosen_status
        else:
            self.last_status = "PASS_SAFE"

        self.last_intervened = changed
        self.last_min_pred_clearance = pred_clr_out
        self.last_ttc_s = ttc_out
        self.last_safe_cmd = (v_out, w_out)
        return (v_out, w_out)


class ShieldedPolicy:
    """将安全护盾包裹在任意底层策略（如 PPO-v5）外部的统一推理接口。"""

    def __init__(
        self,
        policy: Any,
        shield: SafetyShield | None = None,
    ) -> None:
        self.policy = policy
        self.shield = shield if shield is not None else SafetyShield()
        self.last_status: str = "IDLE"
        self.last_trajectory: list[tuple[float, float, float]] = []
        self.last_intervened: bool = False

    @property
    def intervention_rate_pct(self) -> float:
        return self.shield.intervention_rate_pct

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.shield.reset()
        self.last_status = "IDLE"
        self.last_trajectory = []
        self.last_intervened = False

    def get_stats(self) -> dict[str, Any]:
        return self.shield.get_stats()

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
        """先调用底层策略生成标称动作，再通过 2D CBF / TTC 安全护盾过滤。"""
        nom_cmd = self.policy.compute_cmd(
            pose,
            vel,
            path,
            obstacles=obstacles,
            costmap=costmap,
            dist_goal=dist_goal,
        )
        p_status = getattr(self.policy, "last_status", "TRACKING")
        if p_status in ("GOAL_REACHED", "INVALID_INPUT", "EMPTY_PATH", "NAN_OBS_FALLBACK", "NAN_ACTION_FALLBACK", "NAN_CMD_FALLBACK"):
            self.last_status = p_status
            self.last_intervened = False
            self.last_trajectory = getattr(self.policy, "last_trajectory", [])
            return nom_cmd

        safe_cmd = self.shield.filter_cmd(pose, vel, nom_cmd, obstacles)
        self.last_intervened = self.shield.last_intervened
        self.last_status = self.shield.last_status if self.shield.last_intervened else p_status
        self.last_trajectory = getattr(self.policy, "last_trajectory", [])
        return safe_cmd
