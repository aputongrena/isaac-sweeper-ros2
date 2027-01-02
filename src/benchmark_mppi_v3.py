"""v3 动态障碍物与 GPU 批量 MPPI 对比基准脚本。

评估内容：
1. 动态行人场景闭环对比（纯 DWA vs 路径平滑+DWA vs GPU-MPPI [含因果恒速预测]，
   外加可选 GPU-MPPI 无速度快照消融）：
   输出成功率（无碰撞到达率）、到达率、碰撞率、平均到达时间（s）、
   路径/轨迹平滑度（rad/s²）、最小净距（m）与单步规划耗时（ms）。
2. GPU 采样规模与批量多环境吞吐基准（RTX 5090 GPU 1）：
   使用 CUDA Event 同步计时，覆盖 K = 256 / 1024 / 4096 rollouts（B=1）与
   B = 16 / 64 / 256 / 512 / 1024 批量多环境压力测试，并对照纯 NumPy CPU 耗时。
3. CPU NumPy 与 GPU CUDA 数值一致性核对（共享完全相同的 external_noise）。

用法（在 lab5090 GPU 1 上）：
    CUDA_VISIBLE_DEVICES=1 python src/benchmark_mppi_v3.py \
        --backend cuda --out-json /data/lrq/isaac_sweeper_v3_bench/v3_bench.json \
        --out-traces /data/lrq/isaac_sweeper_v3_bench/v3_traces.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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

from dwa_local_planner import Costmap2D, DWAConfig, DWALocalPlanner, InflationConfig  # noqa: E402
from dynamic_obstacles import (  # noqa: E402
    DynamicScenario,
    build_default_furniture,
    build_default_room_walls,
    build_dynamic_scenarios,
)
from mppi_controller import (  # noqa: E402
    CUDA_AVAILABLE,
    TORCH_AVAILABLE,
    MPPIConfig,
    MPPIController,
    resolve_backend,
)
from path_smoother import PathSmoother, PathSmootherConfig, compute_path_metrics  # noqa: E402

if TORCH_AVAILABLE:
    import torch

ROOM_HALF = 4.0
ROBOT_RADIUS = 0.17
DT = 0.10
GOAL_TOL = 0.28
V_MAX = 0.70
W_MAX = 1.10
MAX_ACCEL_V = 1.00
MAX_DECEL_V = 1.50
MAX_ACCEL_W = 2.20

DEFAULT_INFLATION_CFG = InflationConfig(
    robot_radius=ROBOT_RADIUS,
    inflation_radius=0.55,
    cost_scaling_factor=5.0,
)
DEFAULT_SMOOTHER_CFG = PathSmootherConfig(
    mode="hybrid",
    resample_spacing=0.22,
    output_spacing=0.16,
    robot_radius=ROBOT_RADIUS,
    safety_margin=0.04,
)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _step_diff_drive(
    pose: tuple[float, float, float],
    vel: tuple[float, float],
    cmd: tuple[float, float],
    dt: float = DT,
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """统一差速轮动力学推进一步（严格与 benchmark_planners.py 保持一致）。"""
    cur_v, cur_w = vel
    cmd_v = _clamp(float(cmd[0]), 0.0, V_MAX)
    cmd_w = _clamp(float(cmd[1]), -W_MAX, W_MAX)
    next_v = _clamp(cmd_v, cur_v - MAX_DECEL_V * dt, cur_v + MAX_ACCEL_V * dt)
    next_w = _clamp(cmd_w, cur_w - MAX_ACCEL_W * dt, cur_w + MAX_ACCEL_W * dt)

    x, y, yaw = pose
    if abs(next_w) < 1e-6:
        nx = x + next_v * math.cos(yaw) * dt
        ny = y + next_v * math.sin(yaw) * dt
        nyaw = yaw
    else:
        r = next_v / next_w
        nyaw = yaw + next_w * dt
        nx = x + r * (math.sin(nyaw) - math.sin(yaw))
        ny = y + r * (math.cos(yaw) - math.cos(nyaw))
        nyaw = _wrap_angle(nyaw)
    return (nx, ny, nyaw), (next_v, next_w)


def _point_to_aabb_dist(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    x0, x1, y0, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _compute_min_clearance(px: float, py: float, obstacles: list[Any]) -> float:
    best = math.inf
    for obs in obstacles:
        n = len(obs)
        if n == 2:
            d = math.hypot(px - obs[0], py - obs[1]) - ROBOT_RADIUS
        elif n in (3, 5):
            d = math.hypot(px - obs[0], py - obs[1]) - obs[2] - ROBOT_RADIUS
        elif n == 4:
            d = _point_to_aabb_dist(px, py, obs) - ROBOT_RADIUS
        else:
            continue
        if d < best:
            best = d
    return best


@dataclass(frozen=True)
class DynamicScenarioResult:
    """单个规划器在单个动态行人场景上的完整评估结果。"""

    planner: str
    scenario: str
    reached: bool
    collided: bool
    safe_reached: bool
    sim_time_s: float
    steps: int
    min_clearance_m: float
    avg_time_ms: float
    p95_time_ms: float
    smoothness_rad_s2: float
    traj_length_m: float
    path_length_m: float
    smooth_time_ms: float
    smooth_status: str


def _build_costmap_cache(scenarios: list[DynamicScenario]) -> dict[str, Costmap2D]:
    cache: dict[str, Costmap2D] = {}
    for sc in scenarios:
        if sc.costmap_id not in cache:
            cache[sc.costmap_id] = Costmap2D.from_obstacles(
                list(sc.static_obstacles),
                width=160,
                height=160,
                origin_x=-ROOM_HALF,
                origin_y=-ROOM_HALF,
                resolution=0.05,
                lethal_cost=100.0,
                inflation=DEFAULT_INFLATION_CFG,
            )
    return cache


def _pack_frame_obs(obs_list: list[Any], wall_set: set[tuple[float, float, float, float]]) -> list[list[float]]:
    packed: list[list[float]] = []
    for item in obs_list:
        if len(item) == 4 and tuple(item) in wall_set:
            continue
        packed.append([round(float(v), 3) for v in item])
    return packed


def run_dynamic_scenario(
    planner_name: str,
    planner: Any,
    scenario: DynamicScenario,
    *,
    active_path: list[tuple[float, float]] | None = None,
    costmap: Costmap2D | None = None,
    use_dynamic_velocity: bool = False,
    smooth_time_ms: float = 0.0,
    smooth_status: str = "RAW",
    record_trace: bool = False,
) -> tuple[DynamicScenarioResult, dict[str, Any] | None]:
    """在动态行人场景中运行单个规划器闭环仿真并采集全部指标。"""
    ref_path = active_path if active_path is not None else scenario.path
    p_metrics = compute_path_metrics(
        ref_path,
        costmap=costmap,
        obstacles=list(scenario.static_obstacles),
        robot_radius=ROBOT_RADIUS,
    )
    if hasattr(planner, "reset"):
        planner.reset()

    pose = scenario.start
    vel = (0.0, 0.0)
    gx, gy = ref_path[-1]
    wall_set = set(scenario.wall_boxes)

    min_clr = math.inf
    collided = False
    reached = False
    step_times_ms: list[float] = []
    w_jerk_sum = 0.0
    traj_len = 0.0
    steps = 0
    frames: list[dict[str, Any]] = []

    for step in range(scenario.max_steps):
        sim_t = step * DT
        obs_static_snap = scenario.obstacles_at(sim_t)
        obs_input = scenario.planning_obstacles_at(sim_t) if use_dynamic_velocity else obs_static_snap
        clr = _compute_min_clearance(pose[0], pose[1], obs_static_snap)
        if clr < min_clr:
            min_clr = clr
        if clr <= 0.0:
            collided = True

        if math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
            reached = True
            if record_trace:
                frames.append({
                    "t": round(sim_t, 2),
                    "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                    "v": round(vel[0], 3),
                    "w": round(vel[1], 3),
                    "clr": round(clr, 3),
                    "st": "GOAL_REACHED",
                    "arc": [],
                    "fan": [],
                    "obs": _pack_frame_obs(obs_input, wall_set),
                })
            break

        if TORCH_AVAILABLE and getattr(planner, "backend", None) == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if isinstance(planner, DWALocalPlanner):
            cmd = planner.compute_cmd(pose, vel, ref_path, obs_input, costmap=costmap)
        elif isinstance(planner, MPPIController):
            cmd = planner.compute_cmd(pose, vel, ref_path, obs_input, costmap=costmap)
        else:
            cmd = planner.compute_cmd(pose, vel, ref_path, obs_input)
        if TORCH_AVAILABLE and getattr(planner, "backend", None) == "cuda":
            torch.cuda.synchronize()
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if record_trace:
            raw_arc = getattr(planner, "last_trajectory", None) or []
            arc = [[round(pt[0], 3), round(pt[1], 3)] for pt in raw_arc[::2]]
            if raw_arc:
                last_pt = [round(raw_arc[-1][0], 3), round(raw_arc[-1][1], 3)]
                if not arc or arc[-1] != last_pt:
                    arc.append(last_pt)
            fan = getattr(planner, "last_rollouts", None) or []
            # 对回放采样束做轻度稀疏抽样以控制离线单文件 HTML 体积（保持视觉完整性）
            compact_fan = [
                {
                    "w": item["w"],
                    "safe": item["safe"],
                    "pts": [
                        [round(float(p[0]), 2), round(float(p[1]), 2)]
                        for p in item["pts"][::2]
                    ] + ([[round(float(item["pts"][-1][0]), 2), round(float(item["pts"][-1][1]), 2)]] if len(item["pts"]) % 2 == 0 else []),
                }
                for item in fan
            ]
            frames.append({
                "t": round(sim_t, 2),
                "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
                "v": round(vel[0], 3),
                "w": round(vel[1], 3),
                "clr": round(clr, 3),
                "st": getattr(planner, "last_status", "TRACKING"),
                "arc": arc,
                "fan": compact_fan,
                "obs": _pack_frame_obs(obs_input, wall_set),
            })

        prev_pose = pose
        prev_w = vel[1]
        pose, vel = _step_diff_drive(pose, vel, cmd, DT)
        traj_len += math.hypot(pose[0] - prev_pose[0], pose[1] - prev_pose[1])
        w_jerk_sum += abs(vel[1] - prev_w) / DT
        steps += 1

    final_obs = scenario.planning_obstacles_at(steps * DT) if use_dynamic_velocity else scenario.obstacles_at(steps * DT)
    final_clr = _compute_min_clearance(pose[0], pose[1], final_obs)
    if final_clr < min_clr:
        min_clr = final_clr
    if final_clr <= 0.0:
        collided = True
    if not reached and math.hypot(gx - pose[0], gy - pose[1]) <= GOAL_TOL:
        reached = True

    if record_trace and (not frames or frames[-1]["t"] < round(steps * DT, 2)):
        frames.append({
            "t": round(steps * DT, 2),
            "p": [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)],
            "v": round(vel[0], 3),
            "w": round(vel[1], 3),
            "clr": round(final_clr, 3),
            "st": "GOAL_REACHED" if reached else getattr(planner, "last_status", "TIMEOUT"),
            "arc": [],
            "fan": [],
            "obs": _pack_frame_obs(final_obs, wall_set),
        })

    avg_ms = float(np.mean(step_times_ms)) if step_times_ms else 0.0
    p95_ms = float(np.percentile(step_times_ms, 95)) if step_times_ms else 0.0
    smoothness = w_jerk_sum / max(1, steps)
    res = DynamicScenarioResult(
        planner=planner_name,
        scenario=scenario.name,
        reached=reached,
        collided=collided,
        safe_reached=(reached and not collided),
        sim_time_s=round(steps * DT, 2),
        steps=steps,
        min_clearance_m=round(min_clr, 4),
        avg_time_ms=round(avg_ms, 4),
        p95_time_ms=round(p95_ms, 4),
        smoothness_rad_s2=round(smoothness, 4),
        traj_length_m=round(traj_len, 4),
        path_length_m=round(p_metrics.length_m, 4),
        smooth_time_ms=round(smooth_time_ms, 4),
        smooth_status=smooth_status,
    )
    if not record_trace:
        return res, None
    trace = {
        "planner": planner_name,
        "reached": reached,
        "collided": collided,
        "safe_reached": res.safe_reached,
        "sim_time_s": res.sim_time_s,
        "steps": steps,
        "min_clearance_m": round(min_clr, 3),
        "avg_time_ms": round(avg_ms, 3),
        "p95_time_ms": round(p95_ms, 3),
        "smoothness_rad_s2": round(smoothness, 3),
        "traj_length_m": round(traj_len, 3),
        "path_length_m": round(p_metrics.length_m, 3),
        "smooth_time_ms": round(smooth_time_ms, 3),
        "smooth_status": smooth_status,
        "frames": frames,
    }
    return res, trace


def summarize_dynamic_results(results: list[DynamicScenarioResult]) -> list[dict[str, Any]]:
    grouped: dict[str, list[DynamicScenarioResult]] = {}
    for r in results:
        grouped.setdefault(r.planner, []).append(r)

    summaries: list[dict[str, Any]] = []
    for name, items in grouped.items():
        n = len(items)
        reached_cnt = sum(1 for r in items if r.reached)
        safe_cnt = sum(1 for r in items if r.safe_reached)
        coll_cnt = sum(1 for r in items if r.collided)
        reached_times = [r.sim_time_s for r in items if r.reached]
        safe_times = [r.sim_time_s for r in items if r.safe_reached]
        summaries.append({
            "planner": name,
            "scenarios": n,
            "success_rate_pct": round((safe_cnt / max(1, n)) * 100.0, 2),
            "arrival_rate_pct": round((reached_cnt / max(1, n)) * 100.0, 2),
            "collision_rate_pct": round((coll_cnt / max(1, n)) * 100.0, 2),
            "safe_reached": safe_cnt,
            "reached": reached_cnt,
            "collisions": coll_cnt,
            "mean_arrival_time_all_s": round(float(np.mean([r.sim_time_s for r in items])), 3),
            "mean_arrival_time_reached_s": round(float(np.mean(reached_times)), 3) if reached_times else None,
            "mean_arrival_time_safe_s": round(float(np.mean(safe_times)), 3) if safe_times else None,
            "smoothness_rad_s2": round(float(np.mean([r.smoothness_rad_s2 for r in items])), 4),
            "min_clearance_worst_m": round(min(r.min_clearance_m for r in items), 4),
            "min_clearance_mean_m": round(float(np.mean([r.min_clearance_m for r in items])), 4),
            "avg_time_ms": round(float(np.mean([r.avg_time_ms for r in items])), 3),
            "p95_time_ms": round(float(np.mean([r.p95_time_ms for r in items])), 3),
            "avg_traj_length_m": round(float(np.mean([r.traj_length_m for r in items])), 3),
        })
    return summaries


def benchmark_gpu_scaling(
    *,
    rollout_counts: tuple[int, ...] = (256, 1024, 4096),
    batch_configs: tuple[tuple[int, int], ...] = (
        (16, 256),
        (64, 256),
        (256, 256),
        (16, 1024),
        (64, 1024),
        (256, 1024),
        (512, 1024),
        (16, 4096),
        (64, 4096),
        (128, 4096),
    ),
    horizon_steps: int = 20,
    warmup: int = 12,
    iters: int = 60,
    run_cpu_ref: bool = True,
) -> dict[str, Any]:
    """在 RTX 5090 GPU 1 上实测单环境与多环境批量 MPPI 延迟、吞吐与显存峰值。"""
    walls = build_default_room_walls(ROOM_HALF)
    furniture = build_default_furniture()
    static_obs = list(walls + furniture)
    cm = Costmap2D.from_obstacles(
        static_obs,
        width=160,
        height=160,
        origin_x=-ROOM_HALF,
        origin_y=-ROOM_HALF,
        resolution=0.05,
        lethal_cost=100.0,
        inflation=DEFAULT_INFLATION_CFG,
    )
    cm_arr = np.asarray(cm.data, dtype=np.float32)
    cm_arr = np.where(np.isfinite(cm_arr), cm_arr, np.float32(cm.lethal_cost))
    cm_meta = (cm.origin_x, cm.origin_y, cm.resolution, cm.lethal_cost, max(cm.soft_cost_scale, 1.0))

    dyn_obs_list = [
        (1.10, -0.45, 0.22, 0.0, 0.55),
        (1.95, 0.35, 0.21, -0.35, -0.10),
        (0.25, 0.80, 0.20, 0.42, 0.0),
    ]
    sample_path = [(-1.55 + 0.25 * i, -0.20 + 0.08 * math.sin(i * 0.6)) for i in range(16)]

    single_env_gpu: list[dict[str, Any]] = []
    batched_env_gpu: list[dict[str, Any]] = []
    single_env_cpu: list[dict[str, Any]] = []

    if TORCH_AVAILABLE and CUDA_AVAILABLE:
        dev = torch.device("cuda:0")
        cm_torch = torch.from_numpy(cm_arr).to(device=dev, dtype=torch.float32)
        bx_t = torch.tensor(static_obs, device=dev, dtype=torch.float32)

        def _measure_cuda(b_n: int, k_n: int, n_warm: int, n_iter: int) -> dict[str, Any]:
            cfg = MPPIConfig(horizon_steps=horizon_steps, num_samples=k_n, record_fan_count=0, seed=42)
            ctrl = MPPIController(cfg, backend="cuda")
            poses = torch.zeros((b_n, 3), device=dev, dtype=torch.float32)
            poses[:, 0] = -1.55
            poses[:, 1] = -0.20
            vels = torch.zeros((b_n, 2), device=dev, dtype=torch.float32)
            vels[:, 0] = 0.35
            targets = torch.tensor([[2.20, 0.20]], device=dev, dtype=torch.float32).expand(b_n, 2).contiguous()
            paths_t = torch.tensor([sample_path], device=dev, dtype=torch.float32).expand(b_n, len(sample_path), 2).contiguous()
            dy_t = torch.tensor([dyn_obs_list], device=dev, dtype=torch.float32).expand(b_n, len(dyn_obs_list), 5).contiguous()
            nom_u = torch.zeros((b_n, horizon_steps, 2), device=dev, dtype=torch.float32)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

            for _ in range(n_warm):
                ctrl.step_batch_torch(
                    poses, vels, targets, paths_t,
                    static_boxes=bx_t, dynamic_circles=dy_t,
                    costmap_grid=cm_torch, costmap_meta=cm_meta,
                    nominal_u=nom_u, num_samples=k_n, return_rollouts=False,
                )
            torch.cuda.synchronize(dev)

            times_ms: list[float] = []
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            for _ in range(n_iter):
                start_ev.record()
                res = ctrl.step_batch_torch(
                    poses, vels, targets, paths_t,
                    static_boxes=bx_t, dynamic_circles=dy_t,
                    costmap_grid=cm_torch, costmap_meta=cm_meta,
                    nominal_u=nom_u, num_samples=k_n, return_rollouts=False,
                )
                nom_u = res["nominal_u"]
                end_ev.record()
                torch.cuda.synchronize(dev)
                times_ms.append(float(start_ev.elapsed_time(end_ev)))

            # CUDA Graph 单次发射测速（消除 Python eager ~700 个小算子的 CPU 发射瓶颈）
            ext_noise = torch.randn((b_n, k_n, horizon_steps, 2), device=dev, dtype=torch.float32) * 0.3
            side_stream = torch.cuda.Stream(device=dev)
            side_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side_stream):
                for _ in range(4):
                    ctrl.step_batch_torch(
                        poses, vels, targets, paths_t,
                        static_boxes=bx_t, dynamic_circles=dy_t,
                        costmap_grid=cm_torch, costmap_meta=cm_meta,
                        nominal_u=nom_u, num_samples=k_n,
                        external_noise=ext_noise, return_rollouts=False,
                    )
            torch.cuda.current_stream(dev).wait_stream(side_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _g_out = ctrl.step_batch_torch(
                    poses, vels, targets, paths_t,
                    static_boxes=bx_t, dynamic_circles=dy_t,
                    costmap_grid=cm_torch, costmap_meta=cm_meta,
                    nominal_u=nom_u, num_samples=k_n,
                    external_noise=ext_noise, return_rollouts=False,
                )
            torch.cuda.synchronize(dev)
            g_iters = 80 if b_n <= 64 else 35
            g_times: list[float] = []
            for _ in range(g_iters):
                start_ev.record()
                graph.replay()
                end_ev.record()
                torch.cuda.synchronize(dev)
                g_times.append(float(start_ev.elapsed_time(end_ev)))
            graph_mean_ms = float(np.mean(g_times))
            graph_p95_ms = float(np.percentile(g_times, 95))
            graph_calls_s = 1000.0 / max(graph_mean_ms, 1e-6)

            peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
            del graph, _g_out, ext_noise
            mean_ms = float(np.mean(times_ms))
            p50_ms = float(np.percentile(times_ms, 50))
            p95_ms = float(np.percentile(times_ms, 95))
            calls_per_s = 1000.0 / max(mean_ms, 1e-6)
            env_steps_per_s = b_n * calls_per_s
            rollout_steps_per_s = b_n * k_n * horizon_steps * calls_per_s
            print(
                f"[gpu] B={b_n:3d} K={k_n:4d} | eager={mean_ms:6.2f}ms | graph={graph_mean_ms:6.3f}ms "
                f"| graph_env_s={b_n * graph_calls_s:9,.1f} | graph_traj_s={b_n * k_n * horizon_steps * graph_calls_s:13,.0f}",
                flush=True,
            )
            return {
                "batch_envs": b_n,
                "rollouts": k_n,
                "horizon_steps": horizon_steps,
                "mean_ms": round(graph_mean_ms, 4),
                "p50_ms": round(float(np.percentile(g_times, 50)), 4),
                "p95_ms": round(graph_p95_ms, 4),
                "steps_per_s": round(b_n * graph_calls_s, 1),
                "calls_per_s": round(graph_calls_s, 1),
                "rollouts_per_s": round(b_n * k_n * graph_calls_s, 0),
                "traj_steps_per_s": round(b_n * k_n * horizon_steps * graph_calls_s, 0),
                "eager_mean_ms": round(mean_ms, 4),
                "eager_p50_ms": round(p50_ms, 4),
                "eager_p95_ms": round(p95_ms, 4),
                "eager_steps_per_s": round(env_steps_per_s, 1),
                "eager_traj_steps_per_s": round(rollout_steps_per_s, 0),
                "peak_vram_mib": round(peak_mib, 2),
                "iters": g_iters,
                "eager_iters": n_iter,
            }

        for k_n in rollout_counts:
            single_env_gpu.append(_measure_cuda(1, k_n, warmup, iters))

        for b_n, k_n in batch_configs:
            batched_env_gpu.append(_measure_cuda(b_n, k_n, max(6, warmup // 2), max(25, iters // 2)))

    if run_cpu_ref:
        obs_all = list(static_obs) + dyn_obs_list
        for k_n in rollout_counts:
            cpu_iters = 10 if k_n <= 256 else (6 if k_n <= 1024 else 3)
            cfg = MPPIConfig(horizon_steps=horizon_steps, num_samples=k_n, record_fan_count=0, seed=42)
            ctrl_cpu = MPPIController(cfg, backend="numpy")
            # Warmup
            ctrl_cpu.compute_cmd((-1.55, -0.20, 0.0), (0.35, 0.0), sample_path, obs_all, costmap=cm)
            t_list: list[float] = []
            for _ in range(cpu_iters):
                t0 = time.perf_counter()
                ctrl_cpu.compute_cmd((-1.55, -0.20, 0.0), (0.35, 0.0), sample_path, obs_all, costmap=cm)
                t_list.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = float(np.mean(t_list))
            p95_ms = float(np.percentile(t_list, 95))
            single_env_cpu.append({
                "batch_envs": 1,
                "rollouts": k_n,
                "horizon_steps": horizon_steps,
                "mean_ms": round(mean_ms, 3),
                "p95_ms": round(p95_ms, 3),
                "steps_per_s": round(1000.0 / max(mean_ms, 1e-6), 2),
                "iters": cpu_iters,
            })
            print(f"[cpu_ref] K={k_n}: {mean_ms:.2f} ms ({1000.0 / max(mean_ms, 1e-6):.2f} steps/s)", flush=True)

    return {
        "single_env_gpu": single_env_gpu,
        "batched_env_gpu": batched_env_gpu,
        "single_env_cpu_numpy": single_env_cpu,
    }


def check_cpu_gpu_parity() -> dict[str, Any] | None:
    """在共享相同 external_noise 张量的前提下对比 NumPy 与 CUDA 后端输出数值一致性。"""
    if not (TORCH_AVAILABLE and CUDA_AVAILABLE):
        return None
    cfg = MPPIConfig(horizon_steps=20, num_samples=1024, record_fan_count=0, seed=123)
    rng = np.random.default_rng(123)
    ext_noise = rng.standard_normal((1, cfg.num_samples, cfg.horizon_steps, 2), dtype=np.float32)
    ext_noise[..., 0] *= np.float32(cfg.sigma_v)
    ext_noise[..., 1] *= np.float32(cfg.sigma_w)

    pose = (-0.5, 0.0, 0.0)
    vel = (0.30, 0.05)
    path = [(-0.5 + 0.25 * i, 0.0) for i in range(14)]
    obs = build_default_room_walls(ROOM_HALF) + ((1.20, 0.15, 0.22, 0.0, -0.35),)

    c_np = MPPIController(cfg, backend="numpy")
    c_cu = MPPIController(cfg, backend="cuda")
    v_np, w_np = c_np.compute_cmd(pose, vel, path, obs, external_noise=ext_noise)
    v_cu, w_cu = c_cu.compute_cmd(pose, vel, path, obs, external_noise=torch.from_numpy(ext_noise))
    return {
        "numpy_cmd": [round(v_np, 6), round(w_np, 6)],
        "cuda_cmd": [round(v_cu, 6), round(w_cu, 6)],
        "abs_diff_v": round(abs(v_np - v_cu), 6),
        "abs_diff_w": round(abs(w_np - w_cu), 6),
        "numpy_status": c_np.last_status,
        "cuda_status": c_cu.last_status,
    }


def _collect_hw_info(effective_backend: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": getattr(torch, "__version__", None) if TORCH_AVAILABLE else None,
        "cuda_version": torch.version.cuda if (TORCH_AVAILABLE and CUDA_AVAILABLE) else None,
        "backend": effective_backend,
        "gpu_name": None,
        "gpu_capability": None,
        "gpu_total_vram_mib": None,
    }
    if TORCH_AVAILABLE and CUDA_AVAILABLE:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_capability"] = f"{props.major}.{props.minor}"
        info["gpu_total_vram_mib"] = round(props.total_memory / (1024.0 * 1024.0), 1)
    return info


def run_v3_benchmark(
    *,
    backend: str = "auto",
    mppi_samples: int = 1024,
    run_scaling: bool = True,
    record_traces: bool = True,
    include_ablation: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """执行完整 v3 动态基准对比、RTX 5090 缩放测试与可选回放轨迹导出。"""
    eff_backend = resolve_backend(backend)
    scenarios = build_dynamic_scenarios()
    costmaps = _build_costmap_cache(scenarios)
    smoother = PathSmoother(DEFAULT_SMOOTHER_CFG)
    mppi_cfg = MPPIConfig(
        num_samples=mppi_samples,
        horizon_steps=20,
        record_fan_count=12 if record_traces else 0,
        seed=42,
    )
    mppi_planner_name = f"GPU-MPPI ({mppi_samples})" if eff_backend == "cuda" else f"CPU-MPPI ({mppi_samples})"
    mppi_nov_name = f"GPU-MPPI no-vel ({mppi_samples})" if eff_backend == "cuda" else f"CPU-MPPI no-vel ({mppi_samples})"

    results: list[DynamicScenarioResult] = []
    trace_scenarios: list[dict[str, Any]] = []

    for sc in scenarios:
        print(f"[scenario] start {sc.name} ...", flush=True)
        static_cm = costmaps[sc.costmap_id]
        smooth_res = smoother.smooth(sc.path, costmap=static_cm, obstacles=list(sc.static_obstacles))
        runs_trace: dict[str, Any] = {}

        # 1) 纯 DWA（原始折线）
        r_dwa, t_dwa = run_dynamic_scenario(
            "DWA",
            DWALocalPlanner(DWAConfig()),
            sc,
            active_path=sc.path,
            costmap=None,
            use_dynamic_velocity=False,
            record_trace=record_traces,
        )
        results.append(r_dwa)
        if t_dwa is not None:
            runs_trace["DWA"] = t_dwa

        # 2) 路径平滑 + DWA（膨胀层代价图 + 平滑参考线）
        r_sm, t_sm = run_dynamic_scenario(
            "Smoothed + DWA",
            DWALocalPlanner(DWAConfig()),
            sc,
            active_path=smooth_res.path,
            costmap=static_cm,
            use_dynamic_velocity=False,
            smooth_time_ms=smooth_res.elapsed_ms,
            smooth_status=smooth_res.status,
            record_trace=record_traces,
        )
        results.append(r_sm)
        if t_sm is not None:
            runs_trace["Smoothed + DWA"] = t_sm

        # 3) GPU-MPPI（平滑参考线 + 膨胀层 + 瞬时观测速度因果恒速外推）
        mppi_ctrl = MPPIController(mppi_cfg, backend=eff_backend)
        r_mppi, t_mppi = run_dynamic_scenario(
            mppi_planner_name,
            mppi_ctrl,
            sc,
            active_path=smooth_res.path,
            costmap=static_cm,
            use_dynamic_velocity=True,
            smooth_time_ms=smooth_res.elapsed_ms,
            smooth_status=smooth_res.status,
            record_trace=record_traces,
        )
        results.append(r_mppi)
        if t_mppi is not None:
            runs_trace["GPU-MPPI"] = t_mppi

        # 4) 可选公平性消融：GPU-MPPI 不使用速度观测（与 DWA 一样只看瞬时位置）
        if include_ablation:
            mppi_nov = MPPIController(mppi_cfg, backend=eff_backend)
            r_nov, _ = run_dynamic_scenario(
                mppi_nov_name,
                mppi_nov,
                sc,
                active_path=smooth_res.path,
                costmap=static_cm,
                use_dynamic_velocity=False,
                smooth_time_ms=smooth_res.elapsed_ms,
                smooth_status=smooth_res.status,
                record_trace=False,
            )
            results.append(r_nov)

        if record_traces:
            trace_scenarios.append({
                "name": sc.name,
                "description": sc.description,
                "description_en": sc.description_en,
                "dynamic": True,
                "path": [[round(p[0], 3), round(p[1], 3)] for p in sc.path],
                "smoothed_path": [[round(p[0], 3), round(p[1], 3)] for p in smooth_res.path],
                "costmap_id": sc.costmap_id,
                "goal": [round(sc.path[-1][0], 3), round(sc.path[-1][1], 3)],
                "runs": runs_trace,
            })
        print(f"[scenario] done  {sc.name} | DWA(ok={r_dwa.safe_reached}) SmDWA(ok={r_sm.safe_reached}) MPPI(ok={r_mppi.safe_reached}, {r_mppi.avg_time_ms:.2f}ms)", flush=True)

    summaries = summarize_dynamic_results(results)
    print("[scaling] starting RTX 5090 throughput benchmark ...", flush=True)
    scaling = benchmark_gpu_scaling() if run_scaling else None
    parity = check_cpu_gpu_parity()

    report = {
        "hardware": _collect_hw_info(eff_backend),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mppi_config": asdict(mppi_cfg),
        "summaries": summaries,
        "scenario_results": [asdict(r) for r in results],
        "scaling": scaling,
        "parity": parity,
    }
    trace_payload = {"scenarios": trace_scenarios} if record_traces else None
    return report, trace_payload


def print_summary_markdown(report: dict[str, Any]) -> None:
    hw = report["hardware"]
    print(f"=== Hardware: {hw['gpu_name'] or 'CPU-only'} | backend={hw['backend']} | torch={hw['torch']} | cuda={hw['cuda_version']} ===")
    print()
    print("### 动态行人场景对比（8 场景：恒速 / 往返 / 迎面 / 交叉 / 家具走廊）")
    print("| 方案 | 成功率(无碰到达) | 到达率 | 碰撞率 | 平均到达时间(全部/成功, s) | 平滑度(rad/s²) | 最小净距(最差/均值, m) | 单拍耗时(均值/P95, ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in report["summaries"]:
        t_safe = f"{s['mean_arrival_time_safe_s']:.2f}" if s["mean_arrival_time_safe_s"] is not None else "—"
        print(
            f"| {s['planner']} "
            f"| {s['success_rate_pct']:.1f}% ({s['safe_reached']}/{s['scenarios']}) "
            f"| {s['arrival_rate_pct']:.1f}% ({s['reached']}/{s['scenarios']}) "
            f"| {s['collision_rate_pct']:.1f}% ({s['collisions']}/{s['scenarios']}) "
            f"| {s['mean_arrival_time_all_s']:.2f} / {t_safe} "
            f"| {s['smoothness_rad_s2']:.3f} "
            f"| {s['min_clearance_worst_m']:+.3f} / {s['min_clearance_mean_m']:+.3f} "
            f"| {s['avg_time_ms']:.3f} / {s['p95_time_ms']:.3f} |"
        )
    if report.get("parity"):
        p = report["parity"]
        print(f"\nNumPy vs CUDA parity: numpy={p['numpy_cmd']} cuda={p['cuda_cmd']} diff_v={p['abs_diff_v']} diff_w={p['abs_diff_w']}")

    scaling = report.get("scaling")
    if scaling:
        if scaling["single_env_gpu"]:
            print("\n### RTX 5090 GPU 1 单环境采样规模基准（B=1, T=20，CUDA Graph vs Eager）")
            print("| Rollouts (K) | CUDA Graph(ms) | Graph P95(ms) | Graph 吞吐(steps/s) | 轨迹步吞吐(traj-steps/s) | Eager(ms) | 峰值显存(MiB) |")
            print("|---:|---:|---:|---:|---:|---:|---:|")
            for row in scaling["single_env_gpu"]:
                print(
                    f"| {row['rollouts']} | {row['mean_ms']:.3f} | {row['p95_ms']:.3f} "
                    f"| {row['steps_per_s']:.1f} | {row['traj_steps_per_s']:,.0f} "
                    f"| {row.get('eager_mean_ms', row['mean_ms']):.2f} | {row['peak_vram_mib']:.2f} |"
                )
        if scaling["single_env_cpu_numpy"]:
            print("\n### CPU NumPy 回退单环境基准（B=1, T=20）")
            print("| Rollouts (K) | 均值耗时(ms) | P95(ms) | 吞吐(steps/s) |")
            print("|---:|---:|---:|---:|")
            for row in scaling["single_env_cpu_numpy"]:
                print(f"| {row['rollouts']} | {row['mean_ms']:.2f} | {row['p95_ms']:.2f} | {row['steps_per_s']:.2f} |")
        if scaling["batched_env_gpu"]:
            print("\n### RTX 5090 GPU 1 批量多环境压力基准（B × K, T=20，CUDA Graph）")
            print("| 并行环境 (B) | Rollouts (K) | CUDA Graph(ms) | P95(ms) | 环境步吞吐(steps/s) | 轨迹步吞吐(traj-steps/s) | Eager(ms) | 峰值显存(MiB) |")
            print("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for row in scaling["batched_env_gpu"]:
                print(
                    f"| {row['batch_envs']} | {row['rollouts']} | {row['mean_ms']:.3f} | {row['p95_ms']:.3f} "
                    f"| {row['steps_per_s']:,.1f} | {row['traj_steps_per_s']:,.0f} "
                    f"| {row.get('eager_mean_ms', row['mean_ms']):.2f} | {row['peak_vram_mib']:.2f} |"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="v3 动态障碍物与 GPU-MPPI 对比基准")
    parser.add_argument("--backend", default="auto", help="auto / cuda / torch / numpy")
    parser.add_argument("--samples", type=int, default=1024, help="闭环 MPPI 并行采样数 K")
    parser.add_argument("--no-scaling", action="store_true", help="跳过采样规模与多环境压力基准")
    parser.add_argument("--no-ablation", action="store_true", help="跳过无速度观测 MPPI 消融")
    parser.add_argument("--out-json", default="", help="保存完整基准 JSON 报告路径")
    parser.add_argument("--out-traces", default="", help="保存动态场景逐帧回放 JSON 路径")
    args = parser.parse_args()

    report, traces = run_v3_benchmark(
        backend=args.backend,
        mppi_samples=args.samples,
        run_scaling=(not args.no_scaling),
        record_traces=bool(args.out_traces),
        include_ablation=(not args.no_ablation),
    )
    print_summary_markdown(report)

    if args.out_json:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入基准报告：{out_p}")
    if args.out_traces and traces is not None:
        tr_p = pathlib.Path(args.out_traces)
        tr_p.parent.mkdir(parents=True, exist_ok=True)
        tr_p.write_text(json.dumps(traces, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"已写入动态回放轨迹：{tr_p}")


if __name__ == "__main__":
    main()
