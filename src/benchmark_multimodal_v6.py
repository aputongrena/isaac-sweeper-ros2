"""v6 跨模态全量同台评测脚本（输出 docs/v6_multimodal_benchmark.json）。

对比方案：
- PPO-v5（纯向量 64 维 MLP）
- PPO-v6（局部 32×32×2 旋转栅格 CNN + 36 线激光多模态融合）
- PPO-v6 + Safety Shield（多模态策略 + 轻量 2D CBF/TTC 安全护盾）

评测维度：
1. 测试 A（干净 8 动态行人基准）
2. 测试 B（1,000 局严苛 Sim-to-Real 扰动压测：激光噪声 + 随机丢点 + 连续扇区遮挡 + ±12% 打滑 + 1 拍延迟）
3. 测试 C（激光遮挡消融：0% / 15% / 30% 丢点 + 60° / 90° 盲区，验证 CNN 局部栅格 branches 的抗遮挡优势）
4. NumPy ↔ PyTorch CUDA 数值一致性与 CPU / RTX 5090 BF16 / FP32 推理延迟对比。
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
    run_dynamic_scenario,
    summarize_dynamic_results,
)
from benchmark_sim2real_v5 import (  # noqa: E402
    _generate_stress_scenarios_np,
    _ped_obs_at,
    _step_diff_drive_slip,
)
from dynamic_obstacles import build_dynamic_scenarios  # noqa: E402
from mppi_controller import CUDA_AVAILABLE, TORCH_AVAILABLE  # noqa: E402
from multimodal_nav_policy import (  # noqa: E402
    GRID_CHANNELS,
    GRID_SIZE,
    MultimodalNavPolicy,
    VEC_OBS_DIM,
    _map_raw_to_cmd_mm,
    build_multimodal_obs_np,
)
from path_smoother import PathSmoother  # noqa: E402
from rl_ppo_policy import (  # noqa: E402
    MAX_LIDAR_RANGE,
    N_RAYS,
    RLPPOPolicy,
    V_MIN,
    build_observation_np,
    map_raw_action_to_cmd_np,
)
from safety_shield import SafetyShield, SafetyShieldConfig, ShieldedPolicy  # noqa: E402

if TORCH_AVAILABLE:
    import torch
    from train_multimodal_v6 import MultimodalActorCritic


def _load_torch_v6(pol: MultimodalNavPolicy, device: Any) -> Any:
    net = MultimodalActorCritic(hidden=pol.fuse0_w.shape[0], c_out=pol.conv3_w.shape[0]).to(device)
    with torch.no_grad():
        net.conv1.weight.copy_(torch.from_numpy(pol.conv1_w).to(device))
        net.conv1.bias.copy_(torch.from_numpy(pol.conv1_b).to(device))
        net.conv2.weight.copy_(torch.from_numpy(pol.conv2_w).to(device))
        net.conv2.bias.copy_(torch.from_numpy(pol.conv2_b).to(device))
        net.conv3.weight.copy_(torch.from_numpy(pol.conv3_w).to(device))
        net.conv3.bias.copy_(torch.from_numpy(pol.conv3_b).to(device))
        net.vec0.weight.copy_(torch.from_numpy(pol.vec0_w).to(device))
        net.vec0.bias.copy_(torch.from_numpy(pol.vec0_b).to(device))
        net.vec1.weight.copy_(torch.from_numpy(pol.vec1_w).to(device))
        net.vec1.bias.copy_(torch.from_numpy(pol.vec1_b).to(device))
        net.fuse0.weight.copy_(torch.from_numpy(pol.fuse0_w).to(device))
        net.fuse0.bias.copy_(torch.from_numpy(pol.fuse0_b).to(device))
        net.head.weight.copy_(torch.from_numpy(pol.head_w).to(device))
        net.head.bias.copy_(torch.from_numpy(pol.head_b).to(device))
    net.eval()
    return net


def benchmark_v6_inference_and_parity(pol_v6: MultimodalNavPolicy, shield_cfg: SafetyShieldConfig) -> dict[str, Any]:
    sc0 = build_dynamic_scenarios()[0]
    obs_list = sc0.planning_obstacles_at(1.2)
    pose, vel = (-0.1, 0.0, 0.05), (0.35, 0.02)
    shield = SafetyShield(shield_cfg)
    wrapped = ShieldedPolicy(pol_v6, shield)

    for _ in range(20):
        pol_v6.compute_cmd(pose, vel, sc0.path, obs_list)
        wrapped.compute_cmd(pose, vel, sc0.path, obs_list)

    cpu_e2e_ms, cpu_fwd_ms, cpu_sh_ms = [], [], []
    g0, v0 = pol_v6.last_grid.copy(), pol_v6.last_vec.copy()
    for _ in range(250):
        t0 = time.perf_counter()
        pol_v6.compute_cmd(pose, vel, sc0.path, obs_list)
        cpu_e2e_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        pol_v6.forward_raw(g0, v0)
        cpu_fwd_ms.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        wrapped.compute_cmd(pose, vel, sc0.path, obs_list)
        cpu_sh_ms.append((time.perf_counter() - t2) * 1000.0)

    out: dict[str, Any] = {
        "cpu_numpy_v6_e2e_ms": round(float(np.mean(cpu_e2e_ms)), 4),
        "cpu_numpy_v6_e2e_p95_ms": round(float(np.percentile(cpu_e2e_ms, 95)), 4),
        "cpu_numpy_v6_net_only_ms": round(float(np.mean(cpu_fwd_ms)), 4),
        "cpu_numpy_v6_plus_shield_ms": round(float(np.mean(cpu_sh_ms)), 4),
        "parity": None,
        "gpu_inference_fp32_vs_bf16": [],
    }

    if TORCH_AVAILABLE and CUDA_AVAILABLE:
        dev = torch.device("cuda:0")
        net = _load_torch_v6(pol_v6, dev)
        gt = torch.from_numpy(g0[None, ...]).to(dev)
        vt = torch.from_numpy(v0[None, ...]).to(dev)
        with torch.no_grad():
            raw_fp32 = net.actor_mean(gt, vt)[0].cpu().numpy()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_bf16 = net.actor_mean(gt, vt)[0].float().cpu().numpy()
        raw_np = pol_v6.forward_raw(g0, v0)
        out["parity"] = {
            "numpy_raw": [round(float(raw_np[0]), 6), round(float(raw_np[1]), 6)],
            "cuda_fp32_raw": [round(float(raw_fp32[0]), 6), round(float(raw_fp32[1]), 6)],
            "cuda_bf16_raw": [round(float(raw_bf16[0]), 6), round(float(raw_bf16[1]), 6)],
            "max_abs_diff_fp32": float(f"{np.max(np.abs(raw_np - raw_fp32)):.3e}"),
            "max_abs_diff_bf16": float(f"{np.max(np.abs(raw_np - raw_bf16)):.3e}"),
        }

        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        for b_n in (1, 64, 256, 1024):
            xg = torch.randn((b_n, GRID_CHANNELS, GRID_SIZE, GRID_SIZE), device=dev, dtype=torch.float32)
            xv = torch.randn((b_n, VEC_OBS_DIM), device=dev, dtype=torch.float32)
            row: dict[str, Any] = {"batch_size": b_n}
            for prec in ("fp32", "bf16"):
                with torch.no_grad():
                    for _ in range(30):
                        if prec == "bf16":
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                _ = net.actor_mean(xg, xv)
                        else:
                            _ = net.actor_mean(xg, xv)
                    torch.cuda.synchronize(dev)
                    ts = []
                    for _ in range(200):
                        s_ev.record()
                        if prec == "bf16":
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                _ = net.actor_mean(xg, xv)
                        else:
                            _ = net.actor_mean(xg, xv)
                        e_ev.record()
                        torch.cuda.synchronize(dev)
                        ts.append(float(s_ev.elapsed_time(e_ev)))
                row[f"{prec}_mean_ms"] = round(float(np.mean(ts)), 5)
                row[f"{prec}_inf_per_s"] = round(b_n * 1000.0 / max(float(np.mean(ts)), 1e-6), 0)
            out["gpu_inference_fp32_vs_bf16"].append(row)
    return out


def run_stress_mm_1000(
    label: str,
    policy_kind: str,  # "v5" | "v6"
    policy: Any,
    episodes: list[dict[str, Any]],
    *,
    use_shield: bool = False,
    shield_cfg: SafetyShieldConfig | None = None,
    lidar_noise_std_m: float = 0.035,
    lidar_dropout_prob: float = 0.15,
    occ_prob: float = 0.50,
    occ_width_rays: int = 6,  # 60° 扇区遮挡
    ped_vel_noise_std: float = 0.04,
    delay_steps: int = 1,
    max_steps: int = 240,
    noise_seed: int = 20270611,
) -> dict[str, Any]:
    """同场公平评测 v5 纯向量 vs v6 多模态（含激光丢点 + 连续扇区遮挡 + 打滑 + 延迟）。"""
    shield = SafetyShield(shield_cfg) if use_shield else None
    rng = np.random.default_rng(noise_seed)
    inv_l = 1.0 / float(MAX_LIDAR_RANGE)

    safe_cnt = reached_cnt = coll_cnt = to_cnt = 0
    times_all: list[float] = []
    times_safe: list[float] = []
    min_clrs: list[float] = []
    smooth_list: list[float] = []
    step_ms: list[float] = []
    t0_w = time.perf_counter()

    for ep in episodes:
        pose, vel = ep["pose"], ep["vel"]
        boxes, path = ep["boxes"], ep["path"]
        gx, gy = path[-1]
        v_gain, w_gain = ep["v_gain"], ep["w_gain"]
        cmd_q: deque[tuple[float, float]] = deque([vel] * (delay_steps + 1), maxlen=delay_steps + 1)

        has_occ = bool(rng.random() < occ_prob)
        occ_start = int(rng.integers(0, N_RAYS)) if has_occ else 0
        min_clr = math.inf
        collided = reached = False
        w_jerk_sum = 0.0
        steps = 0

        for step in range(max_steps):
            sim_t = step * DT
            dyn_true, stat_c_true = _ped_obs_at(ep, sim_t)
            clr = _compute_min_clearance(pose[0], pose[1], boxes + stat_c_true)
            min_clr = min(min_clr, clr)
            if clr <= 0.0:
                collided = True
            if math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
                reached = True
                break

            noisy_dyn = [
                (px, py, rad, vx + float(rng.normal(0.0, ped_vel_noise_std)), vy + float(rng.normal(0.0, ped_vel_noise_std)))
                for px, py, rad, vx, vy in dyn_true
            ]
            obs_input = boxes + noisy_dyn

            t_s0 = time.perf_counter()
            if policy_kind == "v5":
                obs, _, _, _ = build_observation_np(pose, vel, path, obstacles=obs_input, cfg=policy.cfg)
                lidar_n = np.clip(obs[:N_RAYS] + rng.normal(0.0, lidar_noise_std_m * inv_l, size=N_RAYS).astype(np.float32), 0.0, 1.0)
                if lidar_dropout_prob > 0.0:
                    lidar_n[rng.random(N_RAYS) < lidar_dropout_prob] = 1.0
                if has_occ and occ_width_rays > 0:
                    for k in range(occ_width_rays):
                        lidar_n[(occ_start + k) % N_RAYS] = 1.0
                obs[:N_RAYS] = lidar_n
                nom_cmd = map_raw_action_to_cmd_np(policy.forward_raw(obs), policy.cfg, cur_vel=vel)
            else:
                # 构建与 v5 完全一致的带噪/遮挡激光，再传入 v6 多模态策略
                vec_tmp, _, _, _ = build_observation_np(pose, vel, path, obstacles=obs_input)
                lidar_n = np.clip(vec_tmp[:N_RAYS] + rng.normal(0.0, lidar_noise_std_m * inv_l, size=N_RAYS).astype(np.float32), 0.0, 1.0)
                if lidar_dropout_prob > 0.0:
                    lidar_n[rng.random(N_RAYS) < lidar_dropout_prob] = 1.0
                if has_occ and occ_width_rays > 0:
                    for k in range(occ_width_rays):
                        lidar_n[(occ_start + k) % N_RAYS] = 1.0
                grid, vec, _ = build_multimodal_obs_np(pose, vel, path, obstacles=obs_input, cfg=policy.cfg, lidar_override=lidar_n)
                nom_cmd = _map_raw_to_cmd_mm(policy.forward_raw(grid, vec), policy.cfg, cur_vel=vel)

            eff_cmd = shield.filter_cmd(pose, vel, nom_cmd, obs_input) if shield is not None else nom_cmd
            step_ms.append((time.perf_counter() - t_s0) * 1000.0)

            cmd_q.append(eff_cmd)
            prev_w = vel[1]
            pose, vel = _step_diff_drive_slip(pose, vel, cmd_q[0], v_gain, w_gain, DT)
            w_jerk_sum += abs(vel[1] - prev_w) / DT
            steps += 1

        _, stat_c_end = _ped_obs_at(ep, steps * DT)
        clr_end = _compute_min_clearance(pose[0], pose[1], boxes + stat_c_end)
        min_clr = min(min_clr, clr_end)
        if clr_end <= 0.0:
            collided = True
        if not reached and math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
            reached = True

        if reached and not collided:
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

    wall_s = time.perf_counter() - t0_w
    n = max(1, len(episodes))
    sh_st = shield.get_stats() if shield is not None else None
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
        "intervention_rate_pct": sh_st["intervention_rate_pct"] if sh_st else 0.0,
        "shield_stats": sh_st,
        "avg_time_ms": round(float(np.mean(step_ms)), 4),
        "eval_wall_s": round(wall_s, 2),
    }
    print(
        f"[v6-stress] {label:28s} | sr={out['success_rate_pct']:5.2f}% col={out['collision_rate_pct']:5.2f}% "
        f"| sm={out['smoothness_rad_s2']:.3f} | shield={out['intervention_rate_pct']:5.2f}% | {wall_s:.1f}s",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="v6 跨模态全量同台评测")
    parser.add_argument("--v5-weights", default=str(SRC_DIR / "rl_ppo_weights_v5.npz"))
    parser.add_argument("--v6-weights", required=True)
    parser.add_argument("--train-summary", default="")
    parser.add_argument("--stress-episodes", type=int, default=1000)
    parser.add_argument("--stress-seed", type=int, default=202706)
    parser.add_argument("--out-json", default="docs/v6_multimodal_benchmark.json")
    args = parser.parse_args()

    shield_cfg = SafetyShieldConfig()
    pol_v5 = RLPPOPolicy(args.v5_weights)
    pol_v6 = MultimodalNavPolicy(args.v6_weights)

    # 1) 测试 A：干净 8 动态行人基准
    print("=== 测试 A：干净 8 动态行人基准 ===", flush=True)
    scenarios = build_dynamic_scenarios()
    costmaps = _build_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)
    sh6 = SafetyShield(shield_cfg)
    pol_v6_sh = ShieldedPolicy(pol_v6, sh6)
    res_a = []
    sh_calls = sh_intv = 0
    for sc in scenarios:
        sm_res = smoother.smooth(sc.path, costmap=costmaps[sc.costmap_id], obstacles=list(sc.static_obstacles))
        r5, _ = run_dynamic_scenario("PPO-v5 (vector)", pol_v5, sc, active_path=sm_res.path, use_dynamic_velocity=True)
        r6, _ = run_dynamic_scenario("PPO-v6 (CNN+LiDAR)", pol_v6, sc, active_path=sm_res.path, use_dynamic_velocity=True)
        r6s, _ = run_dynamic_scenario("PPO-v6 + Shield", pol_v6_sh, sc, active_path=sm_res.path, use_dynamic_velocity=True)
        st = sh6.get_stats()
        sh_calls += st["total_calls"]
        sh_intv += st["intervened_calls"]
        res_a.extend([r5, r6, r6s])
        print(
            f"[clean] {sc.name:24s} | v5={int(r5.safe_reached)}({r5.smoothness_rad_s2:.2f}) "
            f"| v6={int(r6.safe_reached)}({r6.min_clearance_m:+.2f},{r6.smoothness_rad_s2:.2f}) "
            f"| v6+sh={int(r6s.safe_reached)}({r6s.min_clearance_m:+.2f},{r6s.smoothness_rad_s2:.2f})",
            flush=True,
        )
    sum_a = summarize_dynamic_results(res_a)
    sh_rate_a = round(100.0 * sh_intv / max(1, sh_calls), 3)
    for s in sum_a:
        s["intervention_rate_pct"] = sh_rate_a if s["planner"] == "PPO-v6 + Shield" else 0.0

    # 2) 测试 B：1,000 局严苛 Sim-to-Real + 激光遮挡压测
    print(f"\n=== 测试 B：{args.stress_episodes} 局严苛 Sim-to-Real + 60° 扇区遮挡压测 ===", flush=True)
    eps = _generate_stress_scenarios_np(args.stress_episodes, args.stress_seed)
    b5 = run_stress_mm_1000("PPO-v5 (vector)", "v5", pol_v5, eps)
    b6 = run_stress_mm_1000("PPO-v6 (CNN+LiDAR)", "v6", pol_v6, eps)
    b6s = run_stress_mm_1000("PPO-v6 + Shield", "v6", pol_v6, eps, use_shield=True, shield_cfg=shield_cfg)

    # 3) 测试 C：极端激光丢点/遮挡消融（300 局共享场景：0% / 15% / 30%+90°盲区）
    print("\n=== 测试 C：抗激光丢点与连续盲区消融（300 局/档） ===", flush=True)
    eps_occ = eps[:300]
    occ_ablation = []
    for tag, dp, op, ow in [
        ("clean_lidar", 0.0, 0.0, 0),
        ("drop15_occ60", 0.15, 0.50, 6),
        ("drop30_occ90", 0.30, 1.00, 9),
    ]:
        r5o = run_stress_mm_1000(f"v5_{tag}", "v5", pol_v5, eps_occ, lidar_dropout_prob=dp, occ_prob=op, occ_width_rays=ow)
        r6o = run_stress_mm_1000(f"v6_{tag}", "v6", pol_v6, eps_occ, lidar_dropout_prob=dp, occ_prob=op, occ_width_rays=ow)
        occ_ablation.append({"condition": tag, "dropout": dp, "occ_prob": op, "occ_rays": ow, "v5": r5o, "v6": r6o})

    infer_parity = benchmark_v6_inference_and_parity(pol_v6, shield_cfg)

    train_meta = None
    if args.train_summary and pathlib.Path(args.train_summary).exists():
        train_meta = json.loads(pathlib.Path(args.train_summary).read_text(encoding="utf-8"))

    hw_info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": getattr(torch, "__version__", None) if TORCH_AVAILABLE else None,
        "cuda_version": torch.version.cuda if (TORCH_AVAILABLE and CUDA_AVAILABLE) else None,
        "gpu_name": torch.cuda.get_device_name(0) if (TORCH_AVAILABLE and CUDA_AVAILABLE) else None,
    }

    report = {
        "hardware": hw_info,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "weights_v5_bytes": pol_v5.weights_bytes,
        "weights_v6_file": pathlib.Path(args.v6_weights).name,
        "weights_v6_bytes": pol_v6.weights_bytes,
        "training_summary": train_meta,
        "inference_and_parity": infer_parity,
        "test_a_clean_8_scenarios": {
            "summaries": sum_a,
            "scenario_results": [asdict(r) for r in res_a],
        },
        "test_b_sim2real_occlusion_1000": {
            "config": {
                "episodes": args.stress_episodes,
                "seed": args.stress_seed,
                "lidar_noise_std_m": 0.035,
                "lidar_dropout_prob": 0.15,
                "sector_occlusion_prob": 0.50,
                "sector_occlusion_deg": 60,
                "wheel_slip_gain_range": [0.88, 1.12],
                "control_delay_steps": 1,
                "ped_vel_noise_std_m_s": 0.04,
            },
            "summaries": [b5, b6, b6s],
        },
        "test_c_occlusion_ablation": occ_ablation,
    }
    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 v6 报告：{out_path}")


if __name__ == "__main__":
    main()
