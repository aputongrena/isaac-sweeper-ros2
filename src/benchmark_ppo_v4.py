"""v4 四方同台基准评估脚本：DWA vs Smoothed+DWA vs GPU-MPPI (1024) vs PPO-RL。

在 `lab5090` RTX 5090 GPU 1（`CUDA_VISIBLE_DEVICES=1`）上完成：
1. 同一套 8 个动态行人基准场景（`dynamic_obstacles.build_dynamic_scenarios()`）上的
   四方闭环同台评估（严格统一差速轮动力学与 `v_min=0.0`，无未来轨迹偷看）；
   额外记录 `PPO-RL (raw path)` 作为去平滑器消融参考；
2. 实测 PyTorch CUDA 单步（B=1）与批量（B=16/64/256/512/1024）策略推理耗时（ms），
   并与纯 NumPy CPU 单步推理耗时对比；
3. 核对 NumPy CPU 推理与 PyTorch CUDA 推理的数值一致性（obs 与 action）；
4. 导出轻量 JSON 报告（默认 `docs/v4_rl_ppo_benchmark.json`）。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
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
    DynamicScenarioResult,
    _build_costmap_cache,
    run_dynamic_scenario,
    summarize_dynamic_results,
)
from dwa_local_planner import DWAConfig, DWALocalPlanner  # noqa: E402
from dynamic_obstacles import build_dynamic_scenarios  # noqa: E402
from mppi_controller import CUDA_AVAILABLE, TORCH_AVAILABLE, MPPIConfig, MPPIController, resolve_backend  # noqa: E402
from path_smoother import PathSmoother  # noqa: E402
from rl_ppo_policy import DEFAULT_WEIGHTS_PATH, OBS_DIM, RLPPOPolicy, V_MAX, V_MIN, W_MAX  # noqa: E402

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn


def _build_torch_actor(policy_np: RLPPOPolicy, device: Any) -> Any:
    """用 `.npz` 权重构建完全等价的 PyTorch Actor，用于 GPU 推理延迟与一致性校验。"""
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


def benchmark_ppo_inference(
    policy_np: RLPPOPolicy,
    *,
    batch_sizes: tuple[int, ...] = (1, 16, 64, 256, 512, 1024),
    warmup: int = 50,
    iters: int = 500,
) -> dict[str, Any]:
    """实测纯 NumPy CPU 与 PyTorch CUDA（B=1 单步与 B<=1024 批量）策略推理延迟与数值一致性。"""
    scenarios = build_dynamic_scenarios()
    sc0 = scenarios[0]
    sample_obs_list = sc0.planning_obstacles_at(1.2)
    sample_pose = (-0.1, 0.0, 0.05)
    sample_vel = (0.35, 0.02)

    # 1) 纯 NumPy CPU 端到端 compute_cmd（含 36 线激光 + 最近行人 + 前向推理）
    for _ in range(30):
        policy_np.compute_cmd(sample_pose, sample_vel, sc0.path, sample_obs_list)
    cpu_e2e_ms: list[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        policy_np.compute_cmd(sample_pose, sample_vel, sc0.path, sample_obs_list)
        cpu_e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2) 纯 NumPy CPU 纯 MLP 前向耗时（B=1）
    sample_obs = policy_np.last_obs.copy()
    for _ in range(50):
        policy_np.forward_raw(sample_obs)
    cpu_mlp_ms: list[float] = []
    for _ in range(2000):
        t0 = time.perf_counter()
        policy_np.forward_raw(sample_obs)
        cpu_mlp_ms.append((time.perf_counter() - t0) * 1000.0)

    cpu_summary = {
        "e2e_mean_ms": round(float(np.mean(cpu_e2e_ms)), 4),
        "e2e_p50_ms": round(float(np.percentile(cpu_e2e_ms, 50)), 4),
        "e2e_p95_ms": round(float(np.percentile(cpu_e2e_ms, 95)), 4),
        "mlp_only_mean_ms": round(float(np.mean(cpu_mlp_ms)), 5),
        "mlp_only_p95_ms": round(float(np.percentile(cpu_mlp_ms, 95)), 5),
    }

    gpu_rows: list[dict[str, Any]] = []
    parity: dict[str, Any] | None = None

    if TORCH_AVAILABLE and CUDA_AVAILABLE:
        dev = torch.device("cuda:0")
        actor = _build_torch_actor(policy_np, dev)

        # 数值一致性检查（NumPy vs PyTorch CUDA）
        obs_t1 = torch.from_numpy(sample_obs[None, :]).to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            raw_cu = actor(obs_t1)[0].detach().cpu().numpy()
        raw_np = policy_np.forward_raw(sample_obs)
        v_cu = float(V_MIN + 0.5 * (np.tanh(raw_cu[0]) + 1.0) * (V_MAX - V_MIN))
        w_cu = float(np.tanh(raw_cu[1]) * W_MAX)
        v_np = float(V_MIN + 0.5 * (np.tanh(raw_np[0]) + 1.0) * (V_MAX - V_MIN))
        w_np = float(np.tanh(raw_np[1]) * W_MAX)
        parity = {
            "numpy_raw": [round(float(raw_np[0]), 6), round(float(raw_np[1]), 6)],
            "cuda_raw": [round(float(raw_cu[0]), 6), round(float(raw_cu[1]), 6)],
            "numpy_cmd": [round(v_np, 6), round(w_np, 6)],
            "cuda_cmd": [round(v_cu, 6), round(w_cu, 6)],
            "abs_diff_raw": round(float(np.max(np.abs(raw_np - raw_cu))), 7),
            "abs_diff_v": round(abs(v_np - v_cu), 7),
            "abs_diff_w": round(abs(w_np - w_cu), 7),
        }

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for b_n in batch_sizes:
            x = torch.randn((b_n, OBS_DIM), device=dev, dtype=torch.float32)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = actor(x)
                torch.cuda.synchronize(dev)

                times_ms: list[float] = []
                for _ in range(iters):
                    start_ev.record()
                    _ = actor(x)
                    end_ev.record()
                    torch.cuda.synchronize(dev)
                    times_ms.append(float(start_ev.elapsed_time(end_ev)))

                # CUDA Graph 单次发射测速（消除 Python kernel launch 开销）
                side = torch.cuda.Stream(device=dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(4):
                        _g_out = actor(x)
                torch.cuda.current_stream(dev).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _g_out = actor(x)
                torch.cuda.synchronize(dev)
                g_times: list[float] = []
                for _ in range(iters):
                    start_ev.record()
                    graph.replay()
                    end_ev.record()
                    torch.cuda.synchronize(dev)
                    g_times.append(float(start_ev.elapsed_time(end_ev)))

            peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
            mean_ms = float(np.mean(times_ms))
            p95_ms = float(np.percentile(times_ms, 95))
            g_mean_ms = float(np.mean(g_times))
            g_p95_ms = float(np.percentile(g_times, 95))
            gpu_rows.append({
                "batch_size": b_n,
                "eager_mean_ms": round(mean_ms, 5),
                "eager_p50_ms": round(float(np.percentile(times_ms, 50)), 5),
                "eager_p95_ms": round(p95_ms, 5),
                "eager_inferences_per_s": round(b_n * 1000.0 / max(mean_ms, 1e-6), 0),
                "graph_mean_ms": round(g_mean_ms, 5),
                "graph_p50_ms": round(float(np.percentile(g_times, 50)), 5),
                "graph_p95_ms": round(g_p95_ms, 5),
                "graph_inferences_per_s": round(b_n * 1000.0 / max(g_mean_ms, 1e-6), 0),
                "peak_vram_mib": round(peak_mib, 2),
                "iters": iters,
            })
            del graph, _g_out, x
            print(
                f"[ppo_gpu] B={b_n:4d} | eager={mean_ms:.4f}ms | graph={g_mean_ms:.4f}ms "
                f"| throughput={b_n * 1000.0 / max(g_mean_ms, 1e-6):12,.0f} inf/s | vram={peak_mib:.2f}MiB",
                flush=True,
            )

    return {
        "cpu_numpy": cpu_summary,
        "gpu_cuda_mlp": gpu_rows,
        "parity": parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v4 四方同台基准评估（DWA vs Smoothed+DWA vs GPU-MPPI vs PPO-RL）")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH))
    parser.add_argument("--train-summary", default="")
    parser.add_argument("--backend", default="auto", help="MPPI 后端：auto / cuda / numpy")
    parser.add_argument("--mppi-samples", type=int, default=1024)
    parser.add_argument("--out-json", default="docs/v4_rl_ppo_benchmark.json")
    args = parser.parse_args()

    eff_backend = resolve_backend(args.backend)
    policy = RLPPOPolicy(args.weights)
    scenarios = build_dynamic_scenarios()
    costmaps = _build_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)
    mppi_cfg = MPPIConfig(num_samples=args.mppi_samples, horizon_steps=20, record_fan_count=0, seed=42)
    mppi_name = f"GPU-MPPI ({args.mppi_samples})" if eff_backend == "cuda" else f"CPU-MPPI ({args.mppi_samples})"

    results: list[DynamicScenarioResult] = []
    ablation_results: list[DynamicScenarioResult] = []

    for sc in scenarios:
        static_cm = costmaps[sc.costmap_id]
        smooth_res = smoother.smooth(sc.path, costmap=static_cm, obstacles=list(sc.static_obstacles))

        # 1) DWA
        r_dwa, _ = run_dynamic_scenario(
            "DWA",
            DWALocalPlanner(DWAConfig()),
            sc,
            active_path=sc.path,
            costmap=None,
            use_dynamic_velocity=False,
        )
        results.append(r_dwa)

        # 2) Smoothed + DWA
        r_sm, _ = run_dynamic_scenario(
            "Smoothed + DWA",
            DWALocalPlanner(DWAConfig()),
            sc,
            active_path=smooth_res.path,
            costmap=static_cm,
            use_dynamic_velocity=False,
            smooth_time_ms=smooth_res.elapsed_ms,
            smooth_status=smooth_res.status,
        )
        results.append(r_sm)

        # 3) GPU-MPPI (1024)
        r_mppi, _ = run_dynamic_scenario(
            mppi_name,
            MPPIController(mppi_cfg, backend=eff_backend),
            sc,
            active_path=smooth_res.path,
            costmap=static_cm,
            use_dynamic_velocity=True,
            smooth_time_ms=smooth_res.elapsed_ms,
            smooth_status=smooth_res.status,
        )
        results.append(r_mppi)

        # 4) PPO-RL（平滑参考路径 + 因果 36 线激光与瞬时动态行人观测）
        r_ppo, _ = run_dynamic_scenario(
            "PPO-RL (v4)",
            policy,
            sc,
            active_path=smooth_res.path,
            costmap=None,
            use_dynamic_velocity=True,
            smooth_time_ms=smooth_res.elapsed_ms,
            smooth_status=smooth_res.status,
        )
        results.append(r_ppo)

        # 额外消融：PPO-RL 直接跟原始折线（无平滑器）
        r_ppo_raw, _ = run_dynamic_scenario(
            "PPO-RL raw-path (v4)",
            policy,
            sc,
            active_path=sc.path,
            costmap=None,
            use_dynamic_velocity=True,
        )
        ablation_results.append(r_ppo_raw)

        print(
            f"[sc] {sc.name:24s} | DWA={int(r_dwa.safe_reached)}({r_dwa.min_clearance_m:+.2f}) "
            f"| SmDWA={int(r_sm.safe_reached)}({r_sm.min_clearance_m:+.2f}) "
            f"| MPPI={int(r_mppi.safe_reached)}({r_mppi.min_clearance_m:+.2f}) "
            f"| PPO={int(r_ppo.safe_reached)}({r_ppo.min_clearance_m:+.2f}, {r_ppo.sim_time_s:.1f}s) "
            f"| PPO_raw={int(r_ppo_raw.safe_reached)}({r_ppo_raw.min_clearance_m:+.2f})",
            flush=True,
        )

    summaries = summarize_dynamic_results(results)
    ablation_summaries = summarize_dynamic_results(ablation_results)
    infer_bench = benchmark_ppo_inference(policy)

    train_meta: dict[str, Any] | None = None
    if args.train_summary and pathlib.Path(args.train_summary).exists():
        raw_train = json.loads(pathlib.Path(args.train_summary).read_text(encoding="utf-8"))
        # 压缩保留关键训练曲线摘要，确保 JSON 轻量易读
        train_meta = {
            "hardware": raw_train.get("hardware"),
            "args": raw_train.get("args"),
            "actor_params": raw_train.get("actor_params"),
            "total_params": raw_train.get("total_params"),
            "total_env_steps": raw_train.get("total_env_steps"),
            "total_updates": raw_train.get("total_updates"),
            "train_wall_s": raw_train.get("train_wall_s"),
            "throughput_env_steps_s": raw_train.get("throughput_env_steps_s"),
            "peak_vram_mib": raw_train.get("peak_vram_mib"),
            "exported_npz_bytes": raw_train.get("exported_npz_bytes"),
            "best_eval": raw_train.get("best_eval"),
            "history": raw_train.get("history", []),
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
        "weights_file": pathlib.Path(args.weights).name,
        "weights_bytes": policy.weights_bytes,
        "kinematics": {
            "v_min": V_MIN,
            "v_max": V_MAX,
            "w_max": W_MAX,
            "robot_radius": 0.17,
            "goal_tol": 0.28,
            "dt": 0.10,
        },
        "training_summary": train_meta,
        "inference_benchmark": infer_bench,
        "summaries": summaries,
        "ablation_summaries": ablation_summaries,
        "scenario_results": [asdict(r) for r in results],
        "ablation_scenario_results": [asdict(r) for r in ablation_results],
    }

    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 四方同台对比表（8 动态行人场景） ===")
    print("| 方案 | 成功率(无碰到达) | 到达率 | 碰撞率 | 平均到达时间(全部/成功, s) | 平滑度(rad/s²) | 最小净距(最差/均值, m) | 单拍耗时(均值/P95, ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries + ablation_summaries:
        t_safe = f"{s['mean_arrival_time_safe_s']:.2f}" if s["mean_arrival_time_safe_s"] is not None else "—"
        print(
            f"| {s['planner']} "
            f"| {s['success_rate_pct']:.1f}% ({s['safe_reached']}/{s['scenarios']}) "
            f"| {s['arrival_rate_pct']:.1f}% ({s['reached']}/{s['scenarios']}) "
            f"| {s['collision_rate_pct']:.1f}% ({s['collisions']}/{s['scenarios']}) "
            f"| {s['mean_arrival_time_all_s']:.2f} / {t_safe} "
            f"| {s['smoothness_rad_s2']:.3f} "
            f"| {s['min_clearance_worst_m']:+.3f} / {s['min_clearance_mean_m']:+.3f} "
            f"| {s['avg_time_ms']:.4f} / {s['p95_time_ms']:.4f} |"
        )
    print(f"\n已写入基准报告：{out_path}（权重体积 {policy.weights_bytes} bytes）")


if __name__ == "__main__":
    main()
