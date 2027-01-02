"""v5 双维度同台实测对比脚本（输出 docs/v5_sim2real_benchmark.json）。

评估内容：
1. 测试 A（干净 8 动态行人基准）：
   DWA vs Smoothed + DWA vs GPU-MPPI (1024) vs PPO-v4 vs PPO-v5 (3-seed mean±std & best) vs PPO-v5 + Shield；
   同时校验 `rl_ppo_weights_v5.npz` 的 NumPy ↔ CUDA 数值一致性与 CPU NumPy 单拍耗时（含安全护盾）。
2. 测试 B（1,000 局严苛 Sim-to-Real 扰动压测）：
   纯程序化随机动态行人场景（固定独立评估种子，绝不与训练/基准重合），同时叠加：
   - 激光测距高斯噪声（0.035 m）；
   - 随机射线丢点（10%，回传 MAX_LIDAR_RANGE）；
   - 轮速增益 / 打滑偏差（±12%，每局独立采样 [0.88, 1.12]）；
   - 1 拍控制延迟（control_delay_steps=1）；
   - 行人速度观测高斯噪声（0.04 m/s）；
   同场公平对比 `PPO-v4` vs `PPO-v5 (best)` vs `PPO-v5 + Shield`（及可选其余种子 3-seed mean±std）。
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import math
import pathlib
import platform
import sys
import time
from typing import Any

import numpy as np

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark_mppi_v3 import (  # noqa: E402
    DEFAULT_SMOOTHER_CFG,
    DT,
    GOAL_TOL,
    ROBOT_RADIUS,
    V_MAX,
    W_MAX,
    _build_costmap_cache,
    _compute_min_clearance,
    _step_diff_drive,
    run_dynamic_scenario,
    summarize_dynamic_results,
)
from dwa_local_planner import DWAConfig, DWALocalPlanner  # noqa: E402
from dynamic_obstacles import build_dynamic_scenarios  # noqa: E402
from mppi_controller import CUDA_AVAILABLE, TORCH_AVAILABLE, MPPIConfig, MPPIController, resolve_backend  # noqa: E402
from path_smoother import PathSmoother  # noqa: E402
from rl_ppo_policy import (  # noqa: E402
    K_NEAREST_PEDS,
    MAX_LIDAR_RANGE,
    N_RAYS,
    OBS_DIM,
    PED_VEL_SCALE,
    RLPPOPolicy,
    V_MIN,
    build_observation_np,
    map_raw_action_to_cmd_np,
)
from safety_shield import SafetyShield, SafetyShieldConfig, ShieldedPolicy  # noqa: E402

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn


def _mean_std(vals: list[float], ndigits: int = 4) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), ndigits),
        "std": round(float(np.std(arr, ddof=1 if len(vals) > 1 else 0)), ndigits),
    }


def _build_torch_actor(policy_np: RLPPOPolicy, device: Any) -> Any:
    h0 = policy_np.w0.shape[0]
    h1 = policy_np.w1.shape[0]
    net = nn.Sequential(
        nn.Linear(OBS_DIM, h0),
        nn.Tanh(),
        nn.Linear(h0, h1),
        nn.Tanh(),
        nn.Linear(h1, 2),
    ).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        net[0].weight.copy_(torch.from_numpy(policy_np.w0).to(device))
        net[0].bias.copy_(torch.from_numpy(policy_np.b0).to(device))
        net[2].weight.copy_(torch.from_numpy(policy_np.w1).to(device))
        net[2].bias.copy_(torch.from_numpy(policy_np.b1).to(device))
        net[4].weight.copy_(torch.from_numpy(policy_np.w2).to(device))
        net[4].bias.copy_(torch.from_numpy(policy_np.b2).to(device))
    net.eval()
    return net


def check_parity_and_latency(policy_v5: RLPPOPolicy, shield_cfg: SafetyShieldConfig) -> dict[str, Any]:
    """核对 v5 权重 NumPy ↔ CUDA 数值一致性，并测量 CPU 端到端与安全护盾耗时。"""
    sc0 = build_dynamic_scenarios()[0]
    obs_list = sc0.planning_obstacles_at(1.2)
    pose = (-0.1, 0.0, 0.05)
    vel = (0.35, 0.02)

    shield = SafetyShield(shield_cfg)
    shielded = ShieldedPolicy(policy_v5, shield)

    # 预热
    for _ in range(30):
        policy_v5.compute_cmd(pose, vel, sc0.path, obs_list)
        shielded.compute_cmd(pose, vel, sc0.path, obs_list)
        shield.filter_cmd(pose, vel, (0.55, 0.0), obs_list)

    ppo_ms: list[float] = []
    sh_only_ms: list[float] = []
    comb_ms: list[float] = []
    for _ in range(400):
        t0 = time.perf_counter()
        policy_v5.compute_cmd(pose, vel, sc0.path, obs_list)
        ppo_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        shield.filter_cmd(pose, vel, (0.55, 0.0), obs_list)
        sh_only_ms.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        shielded.compute_cmd(pose, vel, sc0.path, obs_list)
        comb_ms.append((time.perf_counter() - t2) * 1000.0)

    sample_obs = policy_v5.last_obs.copy()
    parity: dict[str, Any] | None = None
    if TORCH_AVAILABLE and CUDA_AVAILABLE:
        dev = torch.device("cuda:0")
        actor = _build_torch_actor(policy_v5, dev)
        raw_np = policy_v5.forward_raw(sample_obs)
        # 校验多样本随机批一致性（1 + 64 条）
        batch_obs = np.vstack([sample_obs[None, :], np.random.default_rng(7).normal(0.0, 0.5, (64, OBS_DIM)).astype(np.float32)])
        raw_np_b = np.stack([policy_v5.forward_raw(batch_obs[i]) for i in range(batch_obs.shape[0])], axis=0)
        with torch.no_grad():
            raw_cu_b = actor(torch.from_numpy(batch_obs).to(dev)).cpu().numpy()
        raw_cu = raw_cu_b[0]

        v_cu = float(V_MIN + 0.5 * (np.tanh(raw_cu[0]) + 1.0) * (V_MAX - V_MIN))
        w_cu = float(np.tanh(raw_cu[1]) * W_MAX)
        v_np = float(V_MIN + 0.5 * (np.tanh(raw_np[0]) + 1.0) * (V_MAX - V_MIN))
        w_np = float(np.tanh(raw_np[1]) * W_MAX)
        parity = {
            "numpy_raw": [round(float(raw_np[0]), 6), round(float(raw_np[1]), 6)],
            "cuda_raw": [round(float(raw_cu[0]), 6), round(float(raw_cu[1]), 6)],
            "numpy_cmd": [round(v_np, 6), round(w_np, 6)],
            "cuda_cmd": [round(v_cu, 6), round(w_cu, 6)],
            "abs_diff_raw": float(f"{np.max(np.abs(raw_np - raw_cu)):.3e}"),
            "abs_diff_batch_max": float(f"{np.max(np.abs(raw_np_b - raw_cu_b)):.3e}"),
            "abs_diff_v": float(f"{abs(v_np - v_cu):.3e}"),
            "abs_diff_w": float(f"{abs(w_np - w_cu):.3e}"),
        }

    return {
        "cpu_numpy_ppo_v5": {
            "e2e_mean_ms": round(float(np.mean(ppo_ms)), 4),
            "e2e_p95_ms": round(float(np.percentile(ppo_ms, 95)), 4),
        },
        "cpu_numpy_safety_shield_only": {
            "mean_ms": round(float(np.mean(sh_only_ms)), 4),
            "p95_ms": round(float(np.percentile(sh_only_ms, 95)), 4),
        },
        "cpu_numpy_ppo_v5_plus_shield": {
            "e2e_mean_ms": round(float(np.mean(comb_ms)), 4),
            "e2e_p95_ms": round(float(np.percentile(comb_ms, 95)), 4),
        },
        "parity": parity,
    }


def _generate_stress_scenarios_np(num_episodes: int, seed: int) -> list[dict[str, Any]]:
    """生成 1,000 个纯程序化随机动态行人场景（独立种子，完全不接触训练池与 8 基准）。"""
    # 复用 rl_ppo_env 中的几何生成器，保证同样 5 类原型分布且完全独立于训练
    from rl_ppo_env import GPUDynamicAvoidEnv

    dummy = object.__new__(GPUDynamicAvoidEnv)
    dummy.rng = np.random.default_rng(seed)
    dummy.walls_np = np.asarray(
        [
            [-4.12, 4.12, 4.0, 4.12],
            [-4.12, 4.12, -4.12, -4.0],
            [4.0, 4.12, -4.0, 4.0],
            [-4.12, -4.0, -4.0, 4.0],
        ],
        dtype=np.float32,
    )
    rng_p = np.random.default_rng(seed + 777)
    episodes: list[dict[str, Any]] = []
    for _ in range(num_episodes):
        sc = dummy._sample_single_scene()
        # 有效静态盒过滤掉远离的无效填充槽
        valid_boxes = [tuple(float(v) for v in b) for b in sc["boxes"] if b[0] < 50.0]
        path = [(float(pt[0]), float(pt[1])) for pt in sc["path"]]
        # 固定每局打滑系数（±12%：Uniform[0.88, 1.12]）
        v_gain = float(rng_p.uniform(0.88, 1.12))
        w_gain = float(rng_p.uniform(0.88, 1.12))
        episodes.append({
            "pose": (float(sc["pose"][0]), float(sc["pose"][1]), float(sc["pose"][2])),
            "vel": (float(sc["vel"][0]), float(sc["vel"][1])),
            "boxes": valid_boxes,
            "path": path,
            "p_active": sc["p_active"],
            "p_pp": sc["p_pp"],
            "p_start": sc["p_start"],
            "p_end": sc["p_end"],
            "p_vel0": sc["p_vel0"],
            "p_speed": sc["p_speed"],
            "p_dwell": sc["p_dwell"],
            "p_phase": sc["p_phase"],
            "p_radius": sc["p_radius"],
            "v_gain": v_gain,
            "w_gain": w_gain,
        })
    return episodes


def _reflect_1d_f(pos0: float, vel: float, t: float, lo: float, hi: float) -> tuple[float, float]:
    span = hi - lo
    if span <= 1e-6 or abs(vel) <= 1e-9:
        return min(hi, max(lo, pos0)), 0.0
    period = 2.0 * span
    mod = ((pos0 - lo) + vel * t) % period
    if mod <= span:
        return lo + mod, abs(vel)
    return hi - (mod - span), -abs(vel)


def _ped_obs_at(ep: dict[str, Any], t: float) -> tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float]]]:
    """返回时刻 t 的动态行人列表（含速度 5 元组 & 静态圆 3 元组）。"""
    dyn: list[tuple[float, float, float, float, float]] = []
    stat_c: list[tuple[float, float, float]] = []
    for k in range(len(ep["p_active"])):
        if not bool(ep["p_active"][k]):
            continue
        tau = t + float(ep["p_phase"][k])
        sx, sy = float(ep["p_start"][k, 0]), float(ep["p_start"][k, 1])
        rad = float(ep["p_radius"][k])
        if bool(ep["p_pp"][k]):
            ex, ey = float(ep["p_end"][k, 0]), float(ep["p_end"][k, 1])
            dx, dy = ex - sx, ey - sy
            dist = math.hypot(dx, dy)
            spd = float(ep["p_speed"][k])
            if dist <= 1e-6 or spd <= 1e-9:
                px, py, vx, vy = sx, sy, 0.0, 0.0
            else:
                leg = dist / spd
                dwell = float(ep["p_dwell"][k])
                half_p = leg + dwell
                ph = tau % (2.0 * half_p)
                ux, uy = dx / dist, dy / dist
                if ph < leg:
                    frac = ph / leg
                    px, py, vx, vy = sx + dx * frac, sy + dy * frac, ux * spd, uy * spd
                elif ph < half_p:
                    px, py, vx, vy = ex, ey, 0.0, 0.0
                elif (ph - half_p) < leg:
                    frac = (ph - half_p) / leg
                    px, py, vx, vy = ex - dx * frac, ey - dy * frac, -ux * spd, -uy * spd
                else:
                    px, py, vx, vy = sx, sy, 0.0, 0.0
        else:
            vx0, vy0 = float(ep["p_vel0"][k, 0]), float(ep["p_vel0"][k, 1])
            px, vx = _reflect_1d_f(sx, vx0, tau, -3.75 + rad, 3.75 - rad)
            py, vy = _reflect_1d_f(sy, vy0, tau, -3.75 + rad, 3.75 - rad)
        dyn.append((px, py, rad, vx, vy))
        stat_c.append((px, py, rad))
    return dyn, stat_c


def _step_diff_drive_slip(
    pose: tuple[float, float, float],
    vel: tuple[float, float],
    cmd: tuple[float, float],
    v_gain: float,
    w_gain: float,
    dt: float = DT,
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """带轮速打滑偏差 (v_gain, w_gain) 的差速轮运动学推进（控制器观测 vel 不含打滑真值）。"""
    cur_v, cur_w = vel
    cmd_v = max(0.0, min(V_MAX, float(cmd[0])))
    cmd_w = max(-W_MAX, min(W_MAX, float(cmd[1])))
    next_v = max(cur_v - 1.50 * dt, min(cur_v + 1.00 * dt, cmd_v))
    next_w = max(cur_w - 2.20 * dt, min(cur_w + 2.20 * dt, cmd_w))

    exec_v = max(0.0, min(V_MAX * 1.15, next_v * v_gain))
    exec_w = max(-W_MAX * 1.15, min(W_MAX * 1.15, next_w * w_gain))

    x, y, yaw = pose
    if abs(exec_w) < 1e-6:
        nx = x + exec_v * math.cos(yaw) * dt
        ny = y + exec_v * math.sin(yaw) * dt
        nyaw = yaw
    else:
        r = exec_v / exec_w
        nyaw = yaw + exec_w * dt
        nx = x + r * (math.sin(nyaw) - math.sin(yaw))
        ny = y + r * (math.cos(yaw) - math.cos(nyaw))
        nyaw = math.atan2(math.sin(nyaw), math.cos(nyaw))
    return (nx, ny, nyaw), (next_v, next_w)


def run_stress_1000(
    label: str,
    policy: RLPPOPolicy,
    episodes: list[dict[str, Any]],
    *,
    use_shield: bool = False,
    shield_cfg: SafetyShieldConfig | None = None,
    lidar_noise_std_m: float = 0.035,
    lidar_dropout_prob: float = 0.10,
    ped_vel_noise_std: float = 0.04,
    delay_steps: int = 1,
    max_steps: int = 240,
    noise_seed: int = 20270511,
) -> dict[str, Any]:
    """在 1,000 局严苛 Sim-to-Real 扰动场景上评估纯 NumPy 策略（及可选安全护盾）。"""
    shield = SafetyShield(shield_cfg) if use_shield else None
    rng = np.random.default_rng(noise_seed)

    safe_cnt = 0
    reached_cnt = 0
    coll_cnt = 0
    to_cnt = 0
    times_all: list[float] = []
    times_safe: list[float] = []
    min_clrs: list[float] = []
    smooth_list: list[float] = []
    step_ms_all: list[float] = []
    inv_l = 1.0 / float(MAX_LIDAR_RANGE)

    t0_wall = time.perf_counter()
    for ep in episodes:
        if shield is not None:
            # 每局保留全局累计介入计数（不要清空总统计）
            pass
        pose = ep["pose"]
        vel = ep["vel"]
        boxes = ep["boxes"]
        path = ep["path"]
        gx, gy = path[-1]
        v_gain = ep["v_gain"]
        w_gain = ep["w_gain"]

        cmd_q: deque[tuple[float, float]] = deque([vel] * (delay_steps + 1), maxlen=delay_steps + 1)
        min_clr = math.inf
        collided = False
        reached = False
        w_jerk_sum = 0.0
        steps = 0

        for step in range(max_steps):
            sim_t = step * DT
            dyn_true, stat_c_true = _ped_obs_at(ep, sim_t)
            clr = _compute_min_clearance(pose[0], pose[1], boxes + stat_c_true)
            if clr < min_clr:
                min_clr = clr
            if clr <= 0.0:
                collided = True

            if math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
                reached = True
                break

            # 构造与真实传感器完全一致的噪声行人观测（策略与安全护盾共用同一含噪输入，零作弊！）
            noisy_dyn: list[tuple[float, float, float, float, float]] = []
            for px, py, rad, vx, vy in dyn_true:
                nvx = vx + float(rng.normal(0.0, ped_vel_noise_std))
                nvy = vy + float(rng.normal(0.0, ped_vel_noise_std))
                noisy_dyn.append((px, py, rad, nvx, nvy))
            obs_input = boxes + noisy_dyn

            t_s0 = time.perf_counter()
            obs, _, _, _ = build_observation_np(pose, vel, path, obstacles=obs_input, cfg=policy.cfg)
            # 注入激光测距高斯噪声 + 10% 随机射线丢点
            if lidar_noise_std_m > 0.0:
                obs[:N_RAYS] = np.clip(
                    obs[:N_RAYS] + rng.normal(0.0, lidar_noise_std_m * inv_l, size=N_RAYS).astype(np.float32),
                    0.0,
                    1.0,
                )
            if lidar_dropout_prob > 0.0:
                drop = rng.random(N_RAYS) < lidar_dropout_prob
                obs[:N_RAYS][drop] = 1.0
            # 行人观测速度已加噪，直接前向推理
            raw = policy.forward_raw(obs)
            nom_cmd = map_raw_action_to_cmd_np(raw, policy.cfg, cur_vel=vel)
            if shield is not None:
                eff_cmd = shield.filter_cmd(pose, vel, nom_cmd, obs_input)
            else:
                eff_cmd = nom_cmd
            step_ms_all.append((time.perf_counter() - t_s0) * 1000.0)

            cmd_q.append(eff_cmd)
            delayed_cmd = cmd_q[0]

            prev_w = vel[1]
            pose, vel = _step_diff_drive_slip(pose, vel, delayed_cmd, v_gain, w_gain, DT)
            w_jerk_sum += abs(vel[1] - prev_w) / DT
            steps += 1

        # 终态净距检查
        _, stat_c_end = _ped_obs_at(ep, steps * DT)
        final_clr = _compute_min_clearance(pose[0], pose[1], boxes + stat_c_end)
        if final_clr < min_clr:
            min_clr = final_clr
        if final_clr <= 0.0:
            collided = True
        if not reached and math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
            reached = True

        safe = reached and not collided
        if safe:
            safe_cnt += 1
            times_safe.append(steps * DT)
        if reached:
            reached_cnt += 1
        if collided:
            coll_cnt += 1
        if not reached and not collided:
            to_cnt += 1
        times_all.append(steps * DT)
        min_clrs.append(min_clr)
        smooth_list.append(w_jerk_sum / max(1, steps))

    wall_s = time.perf_counter() - t0_wall
    n = max(1, len(episodes))
    sh_stats = shield.get_stats() if shield is not None else None
    out = {
        "planner": label,
        "episodes": len(episodes),
        "success_rate_pct": round(100.0 * safe_cnt / n, 2),
        "arrival_rate_pct": round(100.0 * reached_cnt / n, 2),
        "collision_rate_pct": round(100.0 * coll_cnt / n, 2),
        "timeout_rate_pct": round(100.0 * to_cnt / n, 2),
        "safe_reached": safe_cnt,
        "collisions": coll_cnt,
        "timeouts": to_cnt,
        "mean_arrival_time_all_s": round(float(np.mean(times_all)), 3),
        "mean_arrival_time_safe_s": round(float(np.mean(times_safe)), 3) if times_safe else None,
        "smoothness_rad_s2": round(float(np.mean(smooth_list)), 4),
        "min_clearance_worst_m": round(float(np.min(min_clrs)), 4),
        "min_clearance_p5_m": round(float(np.percentile(min_clrs, 5)), 4),
        "min_clearance_mean_m": round(float(np.mean(min_clrs)), 4),
        "intervention_rate_pct": sh_stats["intervention_rate_pct"] if sh_stats else 0.0,
        "shield_stats": sh_stats,
        "avg_time_ms": round(float(np.mean(step_ms_all)), 4),
        "p95_time_ms": round(float(np.percentile(step_ms_all, 95)), 4),
        "eval_wall_s": round(wall_s, 2),
    }
    print(
        f"[stress-1000] {label:22s} | sr={out['success_rate_pct']:5.2f}% col={out['collision_rate_pct']:5.2f}% "
        f"to={out['timeout_rate_pct']:4.2f}% | sm={out['smoothness_rad_s2']:.3f} rad/s² "
        f"| clr_p5={out['min_clearance_p5_m']:+.3f}m | shield={out['intervention_rate_pct']:5.2f}% "
        f"| {out['avg_time_ms']:.3f}ms/step ({wall_s:.1f}s)",
        flush=True,
    )
    return out


def _run_clean_with_shield_tracking(
    planner_name: str,
    policy: RLPPOPolicy,
    shield_cfg: SafetyShieldConfig,
    scenarios: list[Any],
    smooth_paths: dict[str, tuple[Any, float, str]],
) -> tuple[list[Any], float, dict[str, Any]]:
    """运行干净 8 场景上的 PPO-v5 + Shield 并精确记录护盾介入率。"""
    shield = SafetyShield(shield_cfg)
    wrapped = ShieldedPolicy(policy, shield)
    results = []
    tot_calls = 0
    tot_interv = 0
    tot_cbf = 0
    tot_ttc = 0
    tot_emg = 0
    for sc in scenarios:
        sm_path, sm_ms, sm_st = smooth_paths[sc.name]
        r, _ = run_dynamic_scenario(
            planner_name,
            wrapped,
            sc,
            active_path=sm_path,
            costmap=None,
            use_dynamic_velocity=True,
            smooth_time_ms=sm_ms,
            smooth_status=sm_st,
        )
        results.append(r)
        st = shield.get_stats()
        tot_calls += st["total_calls"]
        tot_interv += st["intervened_calls"]
        tot_cbf += st["cbf_triggered_calls"]
        tot_ttc += st["ttc_triggered_calls"]
        tot_emg += st["emergency_brake_calls"]
    agg_rate = round(100.0 * tot_interv / max(1, tot_calls), 3)
    return results, agg_rate, {
        "total_calls": tot_calls,
        "intervened_calls": tot_interv,
        "cbf_triggered_calls": tot_cbf,
        "ttc_triggered_calls": tot_ttc,
        "emergency_brake_calls": tot_emg,
        "intervention_rate_pct": agg_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v5 双维度同台基准评估（测试 A + 测试 B 1000 局压测）")
    parser.add_argument("--v4-weights", default=str(SRC_DIR / "rl_ppo_weights_v4.npz"))
    parser.add_argument("--v5-best-weights", required=True)
    parser.add_argument("--v5-seed-weights", nargs="+", default=[])
    parser.add_argument("--v5-seed-ids", type=int, nargs="+", default=[42, 100, 2027])
    parser.add_argument("--train-summary", default="")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--mppi-samples", type=int, default=1024)
    parser.add_argument("--stress-episodes", type=int, default=1000)
    parser.add_argument("--stress-seed", type=int, default=202705)
    parser.add_argument("--out-json", default="docs/v5_sim2real_benchmark.json")
    args = parser.parse_args()

    eff_backend = resolve_backend(args.backend)
    shield_cfg = SafetyShieldConfig()
    policy_v4 = RLPPOPolicy(args.v4_weights)
    policy_v5_best = RLPPOPolicy(args.v5_best_weights)

    seed_policies: list[tuple[int, RLPPOPolicy]] = []
    if args.v5_seed_weights:
        for sid, wp in zip(args.v5_seed_ids, args.v5_seed_weights):
            seed_policies.append((int(sid), RLPPOPolicy(wp)))

    # ============================================================
    # 测试 A：干净 8 动态行人基准
    # ============================================================
    print("=== 测试 A：干净 8 动态行人基准 ===", flush=True)
    scenarios = build_dynamic_scenarios()
    costmaps = _build_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)
    mppi_cfg = MPPIConfig(num_samples=args.mppi_samples, horizon_steps=20, record_fan_count=0, seed=42)
    mppi_name = f"GPU-MPPI ({args.mppi_samples})" if eff_backend == "cuda" else f"CPU-MPPI ({args.mppi_samples})"

    smooth_paths: dict[str, tuple[Any, float, str]] = {}
    base_results = []
    for sc in scenarios:
        static_cm = costmaps[sc.costmap_id]
        sm_res = smoother.smooth(sc.path, costmap=static_cm, obstacles=list(sc.static_obstacles))
        smooth_paths[sc.name] = (sm_res.path, sm_res.elapsed_ms, sm_res.status)

        r_dwa, _ = run_dynamic_scenario(
            "DWA", DWALocalPlanner(DWAConfig()), sc, active_path=sc.path, costmap=None, use_dynamic_velocity=False
        )
        r_smdwa, _ = run_dynamic_scenario(
            "Smoothed + DWA",
            DWALocalPlanner(DWAConfig()),
            sc,
            active_path=sm_res.path,
            costmap=static_cm,
            use_dynamic_velocity=False,
            smooth_time_ms=sm_res.elapsed_ms,
            smooth_status=sm_res.status,
        )
        r_mppi, _ = run_dynamic_scenario(
            mppi_name,
            MPPIController(mppi_cfg, backend=eff_backend),
            sc,
            active_path=sm_res.path,
            costmap=static_cm,
            use_dynamic_velocity=True,
            smooth_time_ms=sm_res.elapsed_ms,
            smooth_status=sm_res.status,
        )
        r_v4, _ = run_dynamic_scenario(
            "PPO-v4",
            policy_v4,
            sc,
            active_path=sm_res.path,
            costmap=None,
            use_dynamic_velocity=True,
            smooth_time_ms=sm_res.elapsed_ms,
            smooth_status=sm_res.status,
        )
        r_v5, _ = run_dynamic_scenario(
            "PPO-v5 (best)",
            policy_v5_best,
            sc,
            active_path=sm_res.path,
            costmap=None,
            use_dynamic_velocity=True,
            smooth_time_ms=sm_res.elapsed_ms,
            smooth_status=sm_res.status,
        )
        base_results.extend([r_dwa, r_smdwa, r_mppi, r_v4, r_v5])
        print(
            f"[clean] {sc.name:24s} | MPPI={int(r_mppi.safe_reached)}({r_mppi.smoothness_rad_s2:.2f}) "
            f"| v4={int(r_v4.safe_reached)}({r_v4.smoothness_rad_s2:.2f}) "
            f"| v5={int(r_v5.safe_reached)}({r_v5.min_clearance_m:+.2f}, sm={r_v5.smoothness_rad_s2:.2f})",
            flush=True,
        )

    v5_sh_results, v5_sh_rate, v5_sh_stats = _run_clean_with_shield_tracking(
        "PPO-v5 + Shield", policy_v5_best, shield_cfg, scenarios, smooth_paths
    )
    v4_sh_results, v4_sh_rate, v4_sh_stats = _run_clean_with_shield_tracking(
        "PPO-v4 + Shield", policy_v4, shield_cfg, scenarios, smooth_paths
    )
    base_results.extend(v5_sh_results)

    test_a_summaries = summarize_dynamic_results(base_results)
    for s in test_a_summaries:
        s["intervention_rate_pct"] = v5_sh_rate if s["planner"] == "PPO-v5 + Shield" else 0.0

    # 3 种子分别在测试 A 的表现及 mean ± std
    seed_clean_summaries: list[dict[str, Any]] = []
    seed_clean_agg: dict[str, Any] | None = None
    if seed_policies:
        for sid, sp in seed_policies:
            sr_list = []
            for sc in scenarios:
                sm_path, sm_ms, sm_st = smooth_paths[sc.name]
                r_s, _ = run_dynamic_scenario(
                    f"PPO-v5 (seed={sid})",
                    sp,
                    sc,
                    active_path=sm_path,
                    costmap=None,
                    use_dynamic_velocity=True,
                    smooth_time_ms=sm_ms,
                    smooth_status=sm_st,
                )
                sr_list.append(r_s)
            sum_s = summarize_dynamic_results(sr_list)[0]
            sum_s["seed"] = sid
            sum_s["intervention_rate_pct"] = 0.0
            seed_clean_summaries.append(sum_s)

        seed_clean_agg = {
            "num_seeds": len(seed_clean_summaries),
            "success_rate_pct": _mean_std([x["success_rate_pct"] for x in seed_clean_summaries], 2),
            "collision_rate_pct": _mean_std([x["collision_rate_pct"] for x in seed_clean_summaries], 2),
            "mean_arrival_time_all_s": _mean_std([x["mean_arrival_time_all_s"] for x in seed_clean_summaries], 3),
            "smoothness_rad_s2": _mean_std([x["smoothness_rad_s2"] for x in seed_clean_summaries], 4),
            "min_clearance_worst_m": _mean_std([x["min_clearance_worst_m"] for x in seed_clean_summaries], 4),
            "min_clearance_mean_m": _mean_std([x["min_clearance_mean_m"] for x in seed_clean_summaries], 4),
            "avg_time_ms": _mean_std([x["avg_time_ms"] for x in seed_clean_summaries], 4),
        }

    # 数值一致性与延迟
    parity_latency = check_parity_and_latency(policy_v5_best, shield_cfg)

    # ============================================================
    # 测试 B：1,000 局严苛 Sim-to-Real 扰动压测
    # ============================================================
    print(f"\n=== 测试 B：{args.stress_episodes} 局严苛 Sim-to-Real 扰动压测 ===", flush=True)
    stress_eps = _generate_stress_scenarios_np(args.stress_episodes, args.stress_seed)
    stress_kwargs = {
        "lidar_noise_std_m": 0.035,
        "lidar_dropout_prob": 0.10,
        "ped_vel_noise_std": 0.04,
        "delay_steps": 1,
        "max_steps": 240,
    }
    b_v4 = run_stress_1000("PPO-v4", policy_v4, stress_eps, use_shield=False, **stress_kwargs)
    b_v5 = run_stress_1000("PPO-v5 (best)", policy_v5_best, stress_eps, use_shield=False, **stress_kwargs)
    b_v5_sh = run_stress_1000(
        "PPO-v5 + Shield", policy_v5_best, stress_eps, use_shield=True, shield_cfg=shield_cfg, **stress_kwargs
    )
    b_v4_sh = run_stress_1000(
        "PPO-v4 + Shield", policy_v4, stress_eps, use_shield=True, shield_cfg=shield_cfg, **stress_kwargs
    )

    seed_stress_summaries: list[dict[str, Any]] = []
    seed_stress_agg: dict[str, Any] | None = None
    if seed_policies:
        for sid, sp in seed_policies:
            res_s = run_stress_1000(f"PPO-v5 (seed={sid})", sp, stress_eps, use_shield=False, **stress_kwargs)
            res_s["seed"] = sid
            seed_stress_summaries.append(res_s)
        seed_stress_agg = {
            "num_seeds": len(seed_stress_summaries),
            "success_rate_pct": _mean_std([x["success_rate_pct"] for x in seed_stress_summaries], 2),
            "collision_rate_pct": _mean_std([x["collision_rate_pct"] for x in seed_stress_summaries], 2),
            "timeout_rate_pct": _mean_std([x["timeout_rate_pct"] for x in seed_stress_summaries], 2),
            "smoothness_rad_s2": _mean_std([x["smoothness_rad_s2"] for x in seed_stress_summaries], 4),
            "min_clearance_mean_m": _mean_std([x["min_clearance_mean_m"] for x in seed_stress_summaries], 4),
            "min_clearance_p5_m": _mean_std([x["min_clearance_p5_m"] for x in seed_stress_summaries], 4),
        }

    # 读取 3 种子训练摘要（压缩写入 JSON，保留完整关键曲线）
    train_meta: dict[str, Any] | None = None
    if args.train_summary and pathlib.Path(args.train_summary).exists():
        raw_tr = json.loads(pathlib.Path(args.train_summary).read_text(encoding="utf-8"))
        compact_seeds = []
        for s in raw_tr.get("seeds", []):
            compact_seeds.append({
                "seed": s["seed"],
                "total_env_steps": s["total_env_steps"],
                "total_updates": s["total_updates"],
                "train_wall_s": s["train_wall_s"],
                "throughput_env_steps_s": s["throughput_env_steps_s"],
                "peak_vram_mib": s["peak_vram_mib"],
                "exported_npz_bytes": s["exported_npz_bytes"],
                "best_eval": s["best_eval"],
                "history": s.get("history", []),
            })
        train_meta = {
            "best_seed": raw_tr.get("best_seed"),
            "total_wall_s": raw_tr.get("total_wall_s"),
            "exported_best_npz_bytes": raw_tr.get("exported_best_npz_bytes"),
            "args": raw_tr.get("args"),
            "aggregate_mean_std": raw_tr.get("aggregate_mean_std"),
            "seeds": compact_seeds,
        }

    hw_info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": getattr(torch, "__version__", None) if TORCH_AVAILABLE else None,
        "cuda_version": torch.version.cuda if (TORCH_AVAILABLE and CUDA_AVAILABLE) else None,
        "mppi_backend": eff_backend,
        "gpu_name": None,
        "gpu_capability": None,
        "gpu_total_vram_mib": None,
    }
    if TORCH_AVAILABLE and CUDA_AVAILABLE:
        props = torch.cuda.get_device_properties(0)
        hw_info["gpu_name"] = props.name
        hw_info["gpu_capability"] = f"{props.major}.{props.minor}"
        hw_info["gpu_total_vram_mib"] = round(props.total_memory / (1024.0 * 1024.0), 1)

    report = {
        "hardware": hw_info,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "weights_v4_file": pathlib.Path(args.v4_weights).name,
        "weights_v4_bytes": policy_v4.weights_bytes,
        "weights_v5_file": pathlib.Path(args.v5_best_weights).name,
        "weights_v5_bytes": policy_v5_best.weights_bytes,
        "kinematics": {
            "v_min": V_MIN,
            "v_max": V_MAX,
            "w_max": W_MAX,
            "robot_radius": ROBOT_RADIUS,
            "goal_tol": GOAL_TOL,
            "dt": DT,
        },
        "safety_shield_config": asdict(shield_cfg),
        "stress_test_config": {
            "episodes": args.stress_episodes,
            "seed": args.stress_seed,
            "lidar_noise_std_m": 0.035,
            "lidar_dropout_prob": 0.10,
            "wheel_slip_gain_range": [0.88, 1.12],
            "control_delay_steps": 1,
            "ped_vel_noise_std_m_s": 0.04,
            "max_steps": 240,
        },
        "training_3seed_summary": train_meta,
        "inference_and_parity": parity_latency,
        "test_a_clean_8_scenarios": {
            "summaries": test_a_summaries,
            "v5_shield_stats": v5_sh_stats,
            "v4_shield_ablation": {
                "summary": summarize_dynamic_results(v4_sh_results)[0],
                "shield_stats": v4_sh_stats,
            },
            "v5_3seed_mean_std": seed_clean_agg,
            "v5_per_seed_summaries": seed_clean_summaries,
            "scenario_results": [asdict(r) for r in base_results],
        },
        "test_b_sim2real_stress": {
            "summaries": [b_v4, b_v5, b_v5_sh, b_v4_sh],
            "v5_3seed_mean_std": seed_stress_agg,
            "v5_per_seed_summaries": seed_stress_summaries,
        },
    }

    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 测试 A 汇总表（干净 8 动态行人场景） ===")
    print("| 方案 | 成功率 | 碰撞率 | 到达时间(s) | 平滑度(rad/s²) | 最小净距(最差/均值, m) | 护盾介入率 | 耗时(ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in test_a_summaries:
        print(
            f"| {s['planner']} | {s['success_rate_pct']:.1f}% | {s['collision_rate_pct']:.1f}% "
            f"| {s['mean_arrival_time_all_s']:.2f} | {s['smoothness_rad_s2']:.3f} "
            f"| {s['min_clearance_worst_m']:+.3f} / {s['min_clearance_mean_m']:+.3f} "
            f"| {s['intervention_rate_pct']:.2f}% | {s['avg_time_ms']:.4f} |"
        )
    if seed_clean_agg:
        print(
            f"| PPO-v5 (3-seed mean±std) | "
            f"{seed_clean_agg['success_rate_pct']['mean']:.1f}±{seed_clean_agg['success_rate_pct']['std']:.1f}% | "
            f"{seed_clean_agg['collision_rate_pct']['mean']:.1f}±{seed_clean_agg['collision_rate_pct']['std']:.1f}% | "
            f"{seed_clean_agg['mean_arrival_time_all_s']['mean']:.2f}±{seed_clean_agg['mean_arrival_time_all_s']['std']:.2f} | "
            f"{seed_clean_agg['smoothness_rad_s2']['mean']:.3f}±{seed_clean_agg['smoothness_rad_s2']['std']:.3f} | "
            f"{seed_clean_agg['min_clearance_worst_m']['mean']:+.3f} / {seed_clean_agg['min_clearance_mean_m']['mean']:+.3f} | "
            f"0.00% | {seed_clean_agg['avg_time_ms']['mean']:.4f} |"
        )
    print(f"\n已写入报告：{out_path}")


if __name__ == "__main__":
    main()
