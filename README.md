<div align="center">

# Isaac Sweeper ROS2

**PhysX Differential-Drive Sweeper with a Full Cross-Process ROS2 Autonomy Stack**

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/aputongrena/isaac-sweeper-ros2/actions/workflows/ci.yml/badge.svg)](https://github.com/aputongrena/isaac-sweeper-ros2/actions/workflows/ci.yml)
[![DWA Live Demo](https://img.shields.io/badge/Live_Demo-DWA_Viewer-38BDF8)](https://aputongrena.github.io/demos/dwa-viewer/)
[![Nav Lab Live Demo](https://img.shields.io/badge/Live_Demo-6--Algo_Nav_Lab-0EA5E9)](https://aputongrena.github.io/demos/nav-lab/)
![Isaac Sim 6.2](https://img.shields.io/badge/Isaac_Sim-6.2-76B900?logo=nvidia&logoColor=white)
![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble_(Bundled)-22314E?logo=ros&logoColor=white)
![Physics PhysX](https://img.shields.io/badge/Physics-PhysX_Articulation-00A3E0)
![Tests](https://img.shields.io/badge/pytest-332_passed_(offline)-2EA043)
![GPU MPPI](https://img.shields.io/badge/RTX_5090-675M_traj--steps%2Fs-76B900?logo=nvidia&logoColor=white)
![PPO RL v6](https://img.shields.io/badge/PPO_v6-CNN%2BLiDAR_84.7%25_S2R-00A3E0)
![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)

</div>

A low-cost floor-cleaning robot built **entirely inside NVIDIA Isaac Sim 6.2** (no URDF import, no ground-truth shortcuts) and driven by an **external ROS2 process** over real FastDDS. Two complete stacks are included:

1. **Reactive closed-loop obstacle avoidance (v2):** `/scan` + `/odom` → sector-based avoidance & sim-time stuck recovery → `/cmd_vel`.
2. **Autonomous mapping & navigation (v3.2):** online 2D occupancy grid mapping → inflated distance-field costmap → hand-written 8-neighbour A\* → Pure Pursuit multi-waypoint navigation with dock return.

Both stacks run on a stock Isaac Sim 6.2 / Isaac Lab environment using the bundled ROS2 **Humble** runtime (`isaacsim.ros2.core`) — **no system-wide ROS2 installation and no `sudo` required**.

---

## Live Demos

> **Interactive Browser Demos (zero install):** [DWA vs Pure Pursuit Offline Replay Viewer](https://aputongrena.github.io/demos/dwa-viewer/) · [6-Algorithm Path Planning Lab](https://aputongrena.github.io/demos/nav-lab/) · [DWA Chinese Guide](docs/dwa_local_planner_guide.md)

| Reactive Closed-Loop Avoidance (v2) | Autonomous Mapping + A\* Navigation (v3.2) |
| :---: | :---: |
| ![ROS2 closed-loop avoidance](assets/demo_ros2_closed_loop.gif) | ![Autonomous mapping and A* navigation](assets/demo_nav_a_star.gif) |
| `/cmd_vel` → PhysX wheels → `/scan` + `/odom` → external `rclpy` → `/cmd_vel`. **20.00 s, 8.44 m** real physical travel, 3 close-range avoidances. | Occupancy grid built **solely** from `/scan`; green path is hand-written A\* tracked by Pure Pursuit. **30.00 s, 13.92 m, 73.1 % mapped, 4/4 goals**. |

![Vision perception (HomeLite-YOLO)](assets/demo_vision_perception.gif)

*Separate vision perception render (HomeLite-YOLO weights and training scripts are intentionally excluded from this repository).*

---

## Key Highlights

- **Real Rigid-Body Physics:** `UsdPhysics` articulation with a cylindrical base, two velocity-driven `RevoluteJoint` wheels (`DriveAPI("angular")`), and a low-friction passive front caster. No pose animation.
- **True Cross-Process DDS:** Isaac Sim (Process A) and the autonomy node (Process B) run as **separate OS processes** communicating via `ROS_DOMAIN_ID=77` / `rmw_fastrtps_cpp`.
- **Zero Ground-Truth Navigation:** Process B consumes only `/scan` and `/odom` to build the occupancy grid, inflate obstacles, plan paths with hand-written A\*, and track waypoints with Pure Pursuit.
- **Simulation-Time Discipline:** Every `/scan`, `/odom`, and `/tf` header stamp uses simulation time (`frame / fps`), preventing false timeouts under ~0.1× real-time offscreen rendering.
- **Fixed-Azimuth Overhead Gimbal (v3.2):** Third-person camera sits south of the robot at fixed world azimuth with EMA smoothing (`α = 0.06`), eliminating yaw-induced cuts and wall clipping.
- **Pure-Python DWA Local Planner & 6-Scenario Benchmark:** Zero-heavy-dependency `src/dwa_local_planner.py` aligned with `Costmap2D`, benchmarked against `Pure Pursuit` across 6 static/dynamic scenarios (`src/benchmark_planners.py`), doubling collision-free arrival rate (`33.3% → 66.7%`) with an interactive offline HTML replay viewer (`docs/dwa_benchmark_viewer.html` · **[Live Demo](https://aputongrena.github.io/demos/dwa-viewer/)**).
- **Nav2-Style Inflation Layer + Path Smoother:** Exponential decay inflation layer on `Costmap2D` + pure-Python `src/path_smoother.py` (`gradient` / `cubic_spline` / `hybrid`) with high-density collision-safe fallback, reducing mean max curvature by **`47.8%`** and nearly doubling mean safety margin (**`+0.027 → +0.053 m`**).
- **v3 Dynamic Pedestrians + GPU-Batched Vectorized MPPI:** Adds constant-velocity & ping-pong moving pedestrian environments (`src/dynamic_obstacles.py`) and a dual-backend MPPI sampling controller (`src/mppi_controller.py`: PyTorch CUDA `[B, K, T]` batched rollouts + pure NumPy CPU fallback with **bit-exact parity**, structured evasive anchors, and full-horizon bimodal collision guard). Benchmarked on **RTX 5090 (GPU 1)**, cutting dynamic collision rate **`75.0% → 25.0%`** and hitting **`675.3M traj-steps/s`** via CUDA Graph (`13.9×` faster than CPU NumPy at `K=4096`).
- **v4 GPU-Parallel PPO Dynamic Avoidance Policy:** Trains a lightweight Actor-Critic MLP (`64→128→128→2`, `25,090` actor params) across `B=1024` procedural domain-randomized GPU environments (`src/rl_ppo_env.py`, `src/train_ppo_v4.py`, zero benchmark leakage, `v_min=0.0` aligned). Exports pure-NumPy inference (`src/rl_ppo_policy.py` + `src/rl_ppo_weights_v4.npz`, **`93.2 KB`** `< 500 KB`) achieving **`100.0% (8/8)` collision-free success**, **`0.0%` collisions**, **`8.81 s`** mean arrival, and **`0.315 ms`** CPU step latency (`0.015 ms` CUDA Graph on RTX 5090).
- **Offline Unit Tests, CI & Deep Review:** Standalone `pytest` suite (**271 passed**, 2 skipped without PyTorch; zero GPU/Isaac/ROS2 runtime needed), GitHub Actions offline CI (Ubuntu + Python 3.12), and a prioritized audit in [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md).

---

## System Architecture & ROS2 Data Flow

```mermaid
flowchart LR
    subgraph A["Process A: Isaac Sim 6.2 (Headless)"]
        PH["PhysX Articulation (Base + 2 Wheels + Caster)"]
        SC["Analytic 2D LiDAR (270 deg, 121 beams, 3.5 m)"]
        OD["PhysX Odometry (Sim-Time Stamp)"]
        CAM["Ray-Traced Camera + HUD (1280x720, 30 fps)"]
    end

    subgraph DDS["ROS2 Humble over FastDDS (ROS_DOMAIN_ID=77)"]
        T1["/scan (LaserScan)"]
        T2["/odom (Odometry)"]
        T3["/tf (odom -> base_link)"]
        T4["/cmd_vel (Twist)"]
        T5["/plan, /map, /inflated, /nav_status"]
    end

    subgraph B["Process B: External rclpy Node"]
        AV["Reactive Avoidance (v2: ros_avoid_controller.py)"]
        MP["Online Occupancy Grid (Log-Odds + Ray March)"]
        CM["Multi-Source BFS Costmap (Lethal / Soft Inflation)"]
        AS["Hand-Written 8-Neighbour A* Planner"]
        PP["Pure Pursuit + 4-Goal Sequencer"]
    end

    PH --> SC --> T1
    PH --> OD --> T2
    OD --> T3
    T1 --> AV --> T4
    T2 --> AV
    T1 --> MP
    T2 --> MP
    MP --> CM --> AS --> PP --> T4
    T4 --> PH
    MP --> T5
    CM --> T5
    AS --> T5
    PP --> T5
    T5 --> CAM
```

| Topic | Message Type | Direction | Queue Depth | Purpose |
|---|---|---|:---:|---|
| `/scan` | `sensor_msgs/LaserScan` | A → B | 10 | 270° / 121-beam 2D range measurements (3.5 m max) |
| `/odom` | `nav_msgs/Odometry` | A → B | 10 | PhysX pose with simulation-time header stamp |
| `/tf` | `tf2_msgs/TFMessage` | A → broadcast | 10 | `odom -> base_link` transform |
| `/cmd_vel` | `geometry_msgs/Twist` | B → A | 10 | Linear `v` and angular `w` velocity commands |
| `/plan` | `nav_msgs/Path` | B → A (HUD) | 10 | A\* global path published on each replan |
| `/map` | `nav_msgs/OccupancyGrid` | B → A (HUD) | 10 | Online map (`-1` unknown, `0` free, `100` occupied) |
| `/inflated` | `nav_msgs/OccupancyGrid` | B → A (HUD) | 10 | Inflated costmap (`0`–`100`) |
| `/nav_status` | `std_msgs/String` (JSON) | B → A (HUD) | 1 | Per-tick goal progress, true distance, coverage, latency |

---

## Core Technical Breakdown

### 1. PhysX Differential-Drive Dynamics
- The sweeper chassis is constructed procedurally in USD (`src/ros_nav_sim.py`, `src/ros_sweeper_sim.py`): base rigid body (`1.10 kg`, radius `0.17 m`), two wheel rigid bodies (`0.09 kg` each, radius `0.032 m`, half-track `L = 0.155 m`), `Y`-axis `RevoluteJoint`s with `DriveAPI("angular")` (`stiffness = 0`, `damping = 900`, `maxForce = 60`), and a low-friction passive caster (`μ_s = 0.05`, `μ_d = 0.04`).
- Differential-drive inverse kinematics converts `Twist(v, w)` into left/right wheel linear speeds:

  $$v_l = v - w \cdot L, \qquad v_r = v + w \cdot L, \qquad \omega_{\text{target}} = \mathrm{deg}\!\left(\frac{v_{\text{wheel}}}{r_{\text{wheel}}} \cdot G_w\right)$$

- On this Isaac Sim build, the PhysX velocity drive settles below commanded speed (source comment notes `8.75°/frame` measured vs `16.8°/frame` commanded with clean wheel-ground contact, no slip). An empirical gain `W_GAIN = 2.05` compensates for this damping deficit.

### 2. Cross-Process ROS2 Bridge
- Uses the bundled `isaacsim.ros2.core` Humble runtime (`rmw_fastrtps_cpp`, `ROS_DOMAIN_ID=77`).
- Before enabling `isaacsim.ros2.bridge`, `src/ros2_preload.py` preloads all bundled `.so` files by absolute path with `ctypes.RTLD_GLOBAL` (up to 8 dependency-resolution passes; **344 / 348** `.so` loaded). This bypasses both bare `dlopen` lookup issues inside Kit and the internal `liblibrosidl_runtime_c.so` path-concatenation bug.
- Process A publishes `/scan`, `/odom`, and `/tf` stamped with `frame / fps` (simulation time). Process B drives all planning and timeout logic exclusively from `/odom` stamps.

### 3. Real-Time 2D Occupancy Grid Mapping
- Grid covers an `8 m × 8 m` room (`[-4.0, 4.0) m`) at `0.05 m/cell` (`160 × 160` `float32` log-odds array).
- Analytic 2D ray casting (`laser_scan_analytic`) intersects 121 rays against the four walls and furniture AABBs (used because PhysX `raycast_closest` returned `hit=False` on this stage).
- Each new simulation timestamp updates the grid with fixed-step ray marching (`LO_FREE = -0.45` along the ray, `LO_OCC = +0.90` at hits, clamped to `[-2.4, 2.4]`). *(Note: upgrading fixed-step marching to exact integer Bresenham and aligning occupancy thresholds are tracked in [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md).)*
- Multi-source 8-connected BFS computes a distance field from occupied cells (`logodds > 0.60`), marking `dist <= 3` cells (`0.15 m`) as lethal (`cost = 100`) and decaying linearly across `(3, 7]` cells (`0.15 m`–`0.35 m`).

### 4. Hand-Written A\* Navigation & Replanning
- **8-neighbour A\*** uses Euclidean heuristic `math.hypot`, blocks lethal inflated cells and occupied cells, adds soft inflation penalty inside `R_SOFT`, and keeps unknown cells passable with an extra cost (`+0.55`) so the robot can explore uncharted corridors.
- **Fallback:** if the goal cell falls inside inflation or has no direct path, the planner searches a `17 × 17` cell window around the goal for the nearest safe cell (`dist > R_LETHAL`) and replans.
- **Replanning triggers:** every `REPLAN_DT = 0.50 s` of simulation time, when no valid path exists, or immediately when a newly detected lethal obstacle intrudes into the checked waypoint segment.
- **Pure Pursuit tracking:** picks the first waypoint beyond `LOOKAHEAD = 0.45 m`, computes heading error `α`, slows down on sharp turns and near the goal, and executes the 4-goal sequence `G1 → G2 → G3 → DOCK` (`GOAL_TOL = 0.28 m`, without skipping or zeroing displayed distances).

---

## Measured Results

All numbers below come directly from the recorded runs in [`docs/ros2_closed_loop_report.md`](docs/ros2_closed_loop_report.md) and [`docs/nav_v3_report.md`](docs/nav_v3_report.md) (and baseline notes from the original `README.md`).

| Metric | Reactive Closed-Loop (v2) | Autonomous Nav + A\* (v3.2) |
|---|---|---|
| Simulation duration | 600 frames / 20.00 s @ 30 fps | 900 frames / 30.00 s @ 30 fps |
| Execution wall clock (Sim / Ctrl or Nav) | 184.35 s / 187.49 s | 240.47 s / 243.29 s |
| Drive mode | `PHYSX_DIFF_DRIVE` | `PHYSX_DIFF_DRIVE` |
| Travelled distance (in-sim / `/odom`) | 8.439 m / 8.439 m | 13.916 m / 13.92 m |
| `/scan` published → received | 600 → 599 (3.25 → 3.19 Hz) | 900 → 899 |
| `/odom` published → received | 600 → 599 (3.25 → 3.19 Hz) | 900 → 899 |
| `/cmd_vel` published → received | 1485 → 300 (7.92 → 1.63 Hz) | 3639 → 169 |
| `/plan` / `/map` published | — | 53 / 180 |
| `/tf` broadcast (no local subscriber) | 600 (3.25 Hz) | 900 |
| Close-range avoidance events | 3 (0.45 m → 0.49 m → 0.38 m) | 4 (0.45 m → 0.57 m → 0.51 m → 0.58 m) |
| Mapping coverage (known cells) | — | **73.1 %** |
| A\* replans / latency | — | 53 / ~3 ms typical (25 ms peak on frame 1) |
| Goals reached (`< 0.28 m`) | — | **4 / 4** (`G1 → G2 → G3 → DOCK`) |
| Arrival distances (m) | — | `[0.27, 0.27, 0.27, 0.11]` |
| Final pose `(x, y, yaw)` | `(-3.464, -1.396, 32.56°)` | `(0.517, -1.674, 17.75°)` |
| Recorded MP4 specs | 1280×720, 30 fps, 5.86 Mbps | 1280×720, 30 fps, 5.91 Mbps |

> **Why is `/cmd_vel` received lower than published?** Process A samples the latest `Twist` per physics step (`~3 Hz` wall-clock rate under ray-traced offscreen rendering). In the original v3.2 recording, `spin_once(timeout_sec=0.0)` also ran only one ready callback per frame across 5 subscriptions; this has now been fixed with bounded callback draining (`drain_callbacks`, `P0-03`) and velocity safety clamping (`sanitize_cmd_vel`, `P0-05`).  
> **v1 baseline note:** before the simulation-clock and drive-gain fixes, the wall-clock timeout triggered phantom reversals in open space, travelling only `1.69 m` in 20 s.

### v3.2 Close-Range Avoidance Events (`/scan` front < 0.60 m)

| Sim Time | Position `(x, y)` | Front Range | Scene | Behaviour |
|---|---|---|---|---|
| `t ≈ 5.0 s` | `(+0.22, +0.48)` | `0.45 m` | SW corner of coffee table | Newly mapped edge intrudes on A\* front → immediate replan around corner |
| `t ≈ 9.0 s` | `(+1.37, +1.56)` | `0.57 m` | 1.25 m gap between table & chair (G1) | Obstacles on both sides within 0.6 m → Pure Pursuit threads through |
| `t ≈ 13.0 s` | `(-0.50, +2.17)` | `0.51 m` | Corridor north of table / sofa front | Tracks straight A\* segment with minor heading corrections |
| `t ≈ 16.0 s` | `(-1.66, +2.10)` | `0.58 m` | NW corner of table (heading to G3) | Table blocks line → replan and detour along west side |

---

### Pure Pursuit vs DWA Local Planner (6-Scenario Offline Benchmark)

Reproduce locally via `python src/benchmark_planners.py` or inspect frame-by-frame in the **[online DWA Replay Viewer](https://aputongrena.github.io/demos/dwa-viewer/)** ([local HTML](docs/dwa_benchmark_viewer.html), [guide](docs/dwa_local_planner_guide.md)):

| Planner | Arrival Rate | Collision-Free Arrival | Collisions | Min Clearance (worst / mean) | Avg Time (ms) | Smoothness (rad/s²) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `Pure Pursuit` | `100.0% (6/6)` | `33.3% (2/6)` | `4 / 6` | `-0.410 / -0.099 m` | `0.010` | `0.135` |
| **`DWA`** | `66.7% (4/6)` | **`66.7% (4/6)`** | **`2 / 6`** | **`-0.187 / +0.027 m`** | `11.830` | `0.330` |

### v3 Dynamic Pedestrians: DWA vs Smoothed + DWA vs GPU-MPPI (RTX 5090 GPU 1)

Measured on **`lab5090` RTX 5090 (GPU 1, `CUDA_VISIBLE_DEVICES=1`, PyTorch `2.11.0+cu128`, CUDA `12.8`)** across 8 dynamic moving pedestrian scenarios (`constant_velocity` + `ping_pong`, causal constant-velocity prediction only — zero oracle peeking). Raw JSON: [`docs/v3_gpu_benchmark.json`](docs/v3_gpu_benchmark.json) · Bilingual interactive replay with MPPI rollout fans: **[Live Demo](https://aputongrena.github.io/demos/dwa-viewer/)**.

| Planner | Success (no hit) | Arrival | Collision Rate | Mean Time (all / safe, s) | Smoothness (rad/s²) | Min Clearance (worst / mean, m) | Step Latency (avg / P95, ms) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `DWA` | `12.5% (1/8)` | `87.5% (7/8)` | `75.0% (6/8)` | `15.18 / 11.30` | `0.359` | `-0.351 / -0.121` | `8.546 / 10.805` |
| `Smoothed + DWA` | `25.0% (2/8)` | `87.5% (7/8)` | `62.5% (5/8)` | `14.86 / 15.20` | `0.304` | `-0.363 / -0.109` | `10.438 / 13.447` |
| `GPU-MPPI no-vel (1024)` *(ablation)* | `50.0% (4/8)` | `87.5% (7/8)` | `37.5% (3/8)` | `15.55 / 15.90` | `0.534` | `-0.347 / -0.009` | `38.376 / 38.659` |
| **`GPU-MPPI (1024)`** | **`75.0% (6/8)`** | **`100.0% (8/8)`** | **`25.0% (2/8)`** | **`10.41 / 9.93`** | `0.527` | **`-0.349 / +0.158`** | `40.609 / 39.944` *(eager)* |

> **NumPy ↔ CUDA bit-exact parity:** `numpy=[0.227737, -0.107216]` vs `cuda=[0.227737, -0.107216]` (`diff_v=0.0`, `diff_w=0.0`). Remaining 2 collisions (`ped_headon_constvel`, `crowd_weave_3ped`) stem from the non-reversing chassis limit (`v_min = 0.0`).

#### RTX 5090 GPU 1 Rollout Scaling (`B=1, T=20`, CUDA Graph vs Eager vs CPU NumPy)

| Rollouts (`K`) | CUDA Graph (ms) | Graph P95 (ms) | Throughput (steps/s) | traj-steps/s | Eager (ms) | CPU NumPy (ms) | Speedup (vs CPU) | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `256` | **`3.713`** | `3.686` | `269.4` | `1,379,072` | `38.01` | `8.22` | `2.2×` | `24.97` |
| `1024` | **`3.598`** | `3.582` | `277.9` | `5,691,896` | `38.24` | `17.25` | `4.8×` | `33.95` |
| `4096` | **`3.710`** | `3.696` | `269.5` | `22,081,048` | `38.45` | `51.68` | **`13.9×`** | `45.49` |

> **Why was Eager ~38 ms flat?** Profiling showed Python eager dispatch (~700 small kernel launches per 20-step rollout) hit a host-launch wall across a 2,048× workload span; capturing the loop into a **CUDA Graph** eliminates that gap (`10.2–10.6×` speedup at `B=1`).

#### Batched Multi-Environment Stress Throughput (CUDA Graph, `T=20`)

| Parallel Envs (`B`) | Rollouts (`K`) | CUDA Graph (ms) | Env Throughput (steps/s) | traj-steps/s | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|
| `256` | `256` | `4.730` | **`54,120.3`** | `277,095,744` | `138.32` |
| `512` | `1024` | `15.527` | `32,975.5` | **`675,339,157`** | `681.08` |
| `128` | `4096` | `15.610` | `8,199.7` | `671,721,443` | `705.25` |

### v4 Head-to-Head Benchmark: DWA vs Smoothed + DWA vs GPU-MPPI vs PPO-RL (RTX 5090 GPU 1)

Trained on **`lab5090` RTX 5090 (GPU 1, `CUDA_VISIBLE_DEVICES=1`, PyTorch `2.11.0+cu128`, CUDA `12.8`)** with `B=1024` purely procedural, domain-randomized environments (5 random archetypes: crossing, head-on/overtaking, multi-pedestrian crowds, L/S-turns, random furniture rooms — zero benchmark scenario coordinates used during training). All 4 planners share the exact same 8 dynamic pedestrian scenarios, differential-drive dynamics, and non-reversing limit (`v_min = 0.0`). Raw JSON: [`docs/v4_rl_ppo_benchmark.json`](docs/v4_rl_ppo_benchmark.json) · Weights: `src/rl_ppo_weights_v4.npz` (`95,399 B` / `93.2 KB`, pure NumPy, zero PyTorch needed for inference).

| Planner | Success (no hit) | Arrival | Collision Rate | Mean Time (all / safe, s) | Smoothness (rad/s²) | Min Clearance (worst / mean, m) | Step Latency (avg / P95, ms) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `DWA` | `12.5% (1/8)` | `87.5% (7/8)` | `75.0% (6/8)` | `15.18 / 11.30` | `0.359` | `-0.351 / -0.121` | `8.369 / 10.715` |
| `Smoothed + DWA` | `25.0% (2/8)` | `87.5% (7/8)` | `62.5% (5/8)` | `14.86 / 15.20` | `0.304` | `-0.363 / -0.109` | `10.374 / 13.360` |
| `GPU-MPPI (1024)` | `75.0% (6/8)` | `100.0% (8/8)` | `25.0% (2/8)` | `10.41 / 9.93` | `0.527` | `-0.349 / +0.158` | `39.698 / 39.248` *(eager)* |
| **`PPO-RL (v4)`** | **`100.0% (8/8)`** | **`100.0% (8/8)`** | **`0.0% (0/8)`** | **`8.81 / 8.81`** | `1.144` | **`+0.054 / +0.551`** | **`0.315 / 0.324`** *(CPU NumPy)* |
| `PPO-RL raw-path (v4)` *(no smoother)* | `100.0% (8/8)` | `100.0% (8/8)` | `0.0% (0/8)` | `8.78 / 8.78` | `1.148` | `+0.053 / +0.545` | `0.306 / 0.315` *(CPU NumPy)* |

> **Training summary & honest tradeoff:** `7,995,392` env-steps (`244` updates) finished in **`188.0 s`** at **`42,534 env-steps/s`** (`60.1 MiB` peak VRAM), reaching **`86.72%`** collision-free success (`0.0%` timeout, `+0.467 m` mean min clearance) on 256 held-out randomized eval envs at update `210` (`6.88M` steps). Unlike DWA/MPPI, PPO-RL executes proactive wider steering arcs (`5.62 m` avg traj vs `4.73 m` MPPI), solving both `ped_headon_constvel` (`+0.92 m`) and `crowd_weave_3ped` (`+0.53 m`) without reversing, at the cost of higher angular-acceleration agility (`1.144 rad/s²` vs `0.527` MPPI / `0.304` Smoothed+DWA). **NumPy ↔ CUDA parity:** `abs_diff_raw = 2e-7`, `abs_diff_v = 1e-7`, `abs_diff_w = 0.0`.

#### PPO-RL (v4) Actor Inference Latency (RTX 5090 GPU 1 vs Pure NumPy CPU)

| Backend / Batch (`B`) | Eager (ms) | CUDA Graph (ms) | Graph P95 (ms) | Throughput (inf/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| CPU NumPy (`B=1`, full `compute_cmd` w/ 36-ray LiDAR) | `0.2871` | — | `0.2939` *(P95)* | `3,483` | — |
| CPU NumPy (`B=1`, MLP only) | `0.0108` | — | `0.0107` *(P95)* | `93,023` | — |
| PyTorch CUDA (`B=1`) | `0.1145` | **`0.0150`** | `0.0153` | `66,812` | `27.47` |
| PyTorch CUDA (`B=64`) | `0.1353` | `0.0227` | `0.0231` | `2,821,479` | `45.80` |
| PyTorch CUDA (`B=256`) | `0.1340` | `0.0248` | `0.0251` | `10,331,459` | `55.16` |
| PyTorch CUDA (`B=1024`) | `0.1299` | **`0.0245`** | `0.0250` | **`41,772,512`** | `74.36` |

### v5 Sim-to-Real Smooth PPO (3-Seed) + 2D CBF/TTC Safety Shield (RTX 5090 GPU 1)

Trained on **`lab5090` RTX 5090 (GPU 1, `CUDA_VISIBLE_DEVICES=1`)** across **3 independent seeds (`42, 100, 2027`) × `13,762,560` env-steps (`420` updates, `B=1024`)** using purely procedural domain randomization (LiDAR noise `0.02–0.05 m`, ray dropout `5%–15%`, wheel slip `±10%–15%`, `0–2` step control delay, pedestrian velocity noise `0.03–0.08 m/s`, zero benchmark coordinates leaked) combined with **CAPS-T/S** deterministic policy smoothness regularization and a pure-NumPy sub-millisecond **2D CBF / forward TTC Safety Shield**. Raw JSON: [`docs/v5_sim2real_benchmark.json`](docs/v5_sim2real_benchmark.json) · Weights: `src/rl_ppo_weights_v5.npz` (`95,670 B` / `93.4 KB`, `seed=100`, `< 500 KB`).

#### Test A: Clean 8 Dynamic Pedestrian Benchmark

| Planner | Success (no hit) | Collision Rate | Mean Time (s) | Smoothness (rad/s²) | Min Clearance (worst / mean, m) | Shield Intv (%) | Latency (avg, ms) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| `DWA` | `12.5%` | `75.0%` | `15.18` | `0.359` | `-0.351 / -0.121` | `0.00%` | `8.459` |
| `Smoothed + DWA` | `25.0%` | `62.5%` | `14.86` | `0.304` | `-0.363 / -0.109` | `0.00%` | `10.520` |
| `GPU-MPPI (1024)` | `75.0%` | `25.0%` | `10.41` | `0.527` | `-0.349 / +0.158` | `0.00%` | `40.619` *(eager)* |
| `PPO-v4` | `100.0%` | `0.0%` | `8.81` | `1.144` | `+0.054 / +0.551` | `0.00%` | `0.316` |
| `PPO-v5 (3-seed mean±std)` | `91.7±14.4%` | `4.2±7.2%` | `9.43±1.35` | **`0.327±0.014`** | `+0.041 / +0.494` | `0.00%` | `0.310` |
| **`PPO-v5 (best, seed=100)`** | **`100.0% (8/8)`** | **`0.0%`** | `9.05` | **`0.326`** | **`+0.230 / +0.552`** | `0.00%` | **`0.313`** |
| **`PPO-v5 + Shield`** | **`100.0% (8/8)`** | **`0.0%`** | `9.20` | **`0.326`** | **`+0.278 / +0.546`** | **`2.17%`** | **`0.727`** |

> **3-seed training summary (`1,372.2 s` total):** throughput **`30,340 ± 174 env-steps/s`**, peak VRAM **`79.39 ± 0.00 MiB`**. Held-out clean eval: **`81.12 ± 4.31%`** SR (`0.364 ± 0.013 rad/s²`); held-out harsh Sim-to-Real eval: **`77.60 ± 2.15%`** SR (`0.459 ± 0.026 rad/s²`). On clean 8 scenarios, `PPO-v5` is **3.5× smoother than `PPO-v4`** (`0.326` vs `1.144`) and **38% smoother than `GPU-MPPI`** (`0.527`), raises worst clearance **4.3×** (`+0.054 → +0.230 m`, `+0.278 m` w/ Shield), and triggers **10× fewer** shield interventions than `PPO-v4 + Shield` (`2.17%` vs `21.50%`). **NumPy ↔ CUDA parity:** `abs_diff_raw = 5.96e-8` (`batch_max = 4.77e-7`), `abs_diff_v = 0.0`, `abs_diff_w = 5.96e-8`.

#### Test B: 1,000-Episode Harsh Sim-to-Real Stress Test

Every episode overlays LiDAR noise `0.035 m` + `10%` ray dropout + `±12%` wheel slip + `1`-step actuation delay + `0.04 m/s` pedestrian velocity noise (both policy and shield consume noisy observations):

| Planner | Success (%) | Collision (%) | Timeout (%) | Smoothness (rad/s²) | Min Clearance (P5 / mean, m) | Shield Intv (%) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PPO-v4` | `83.90%` | `15.60%` | `0.50%` | `0.938` | `-0.193 / +0.400` | `0.00%` | `0.292` |
| `PPO-v5 (3-seed mean±std)` | `76.90±2.35%` | `22.03±2.35%` | `1.07±0.06%` | **`0.404±0.012`** | `-0.255 / +0.356` | `0.00%` | `0.290` |
| `PPO-v5 (best, seed=100)` | `77.00%` | `22.00%` | `1.00%` | **`0.409`** | `-0.264 / +0.373` | `0.00%` | `0.291` |
| **`PPO-v5 + Shield`** | **`83.40%`** | **`13.00%`** | `3.60%` | **`0.433`** | `-0.234 / +0.406` | **`11.72%`** | `0.746` |
| `PPO-v4 + Shield` *(ablation)* | `87.40%` | `11.10%` | `1.50%` | `0.948` | `-0.201 / +0.429` | `8.87%` | `0.739` |

> **Honest engineering tradeoff:** Aggressive angular-acceleration smoothing slightly trades off pure-policy reactive agility under combined `10%` dropout + `1`-step delay (`77.0%` vs `83.9%`); adding the `0.24 ms` pure-NumPy 2D CBF/TTC Safety Shield slashes `PPO-v5` collisions by **`-9.0%`** (`22.0% → 13.0%`, beating unshielded `PPO-v4` `15.6%`) while keeping smoothness at **`0.433 rad/s²`** (`2.2×` smoother than `v4`).

### v6 Multimodal End-to-End Policy: Egocentric 32×32 CNN + 36-Ray LiDAR + BF16 (RTX 5090 GPU 1)

Trained on **`lab5090` RTX 5090 (GPU 1, `CUDA_VISIBLE_DEVICES=1`)** with `torch.amp.autocast('cuda', dtype=torch.bfloat16)` across **`11,796,480` env-steps (`480` updates, `B=1024, T=24`)** combining a yaw-aligned `32×32×2` egocentric occupancy grid (Ch0: static obstacles; Ch1: causal dynamic pedestrian predicted trajectory heatmap) encoded via 3-layer strided Conv2D (`2→16→32→48`) + GlobalAvgPool (+ zero-param L/R polarity diff) with a 46-dim LiDAR/goal/velocity MLP (`50,402` actor params, pure-NumPy `src/multimodal_weights_v6.npz` = **`190,963 B` / `186.5 KB`**, `< 800 KB`). Raw JSON: [`docs/v6_multimodal_benchmark.json`](docs/v6_multimodal_benchmark.json).

#### Clean 8 Dynamic Scenarios & 1,000-Episode Sim-to-Real + 60° Blind-Sector Stress Test

| Benchmark | Planner | Success (%) | Collision (%) | Mean Time (s) | Smoothness (rad/s²) | Min Clearance (worst or P5 / mean, m) | Shield Intv (%) | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean (8) | `PPO-v5 (vector)` | `100.0%` | `0.0%` | `9.05` | `0.326` | `+0.230 / +0.552` | `0.00%` | **`0.316`** |
| Clean (8) | **`PPO-v6 (CNN+LiDAR)`** | **`100.0%`** | **`0.0%`** | **`8.90`** | **`0.323`** | `+0.246 /` **`+0.575`** | `0.00%` | `1.018` |
| Clean (8) | **`PPO-v6 + Shield`** | **`100.0%`** | **`0.0%`** | `9.00` | **`0.324`** | **`+0.247`** `/ +0.561` | **`1.25%`** | `1.418` |
| Stress (1,000) | `PPO-v5 (vector)` | `77.30%` | `21.20%` | — | `0.425` | `-0.255 / +0.388` | `0.00%` | **`0.295`** |
| Stress (1,000) | `PPO-v6 (CNN+LiDAR)` | `78.30%` | `20.80%` | — | **`0.378`** | `-0.232 / +0.418` | `0.00%` | `1.103` |
| Stress (1,000) | **`PPO-v6 + Shield`** | **`84.70%`** | **`12.20%`** | — | `0.403` | **`-0.208 / +0.449`** | **`10.72%`** | `1.570` |

#### LiDAR Dropout & Blind-Sector Occlusion Ablation (300 shared episodes/level)

| Condition | `PPO-v5` SR / Col / Sm | **`PPO-v6` SR / Col / Sm** | v6 Gain |
|---|---:|---:|---:|
| Clean LiDAR (`0%` drop, `0°` blind) | `77.00% / 21.00% / 0.333` | **`83.67% / 14.67% / 0.346`** | **`+6.67%` SR, `-6.33%` col** |
| `15%` drop + `60°` blind sector | `78.00% / 21.33% / 0.423` | **`80.67% / 18.33% / 0.375`** | **`+2.67%` SR, `-3.00%` col** |
| `30%` drop + `90°` blind sector | `75.00% / 24.00% / 0.443` | **`80.67% / 18.67% / 0.383`** | **`+5.67%` SR, `-5.33%` col** |

> **BF16 vs FP32 profiling & parity (RTX 5090 GPU 1, `B=4096` train step):** `FP32 = 6.738 ms` (`607,870 samples/s`, `423.9 MiB`) vs `BF16 = 9.223 ms` (`444,100 samples/s`, **`272.9 MiB` — `35.6%` VRAM saved**; `0.73×` throughput on this compact 50K-param CNN because autocast cast overhead outweighs Tensor Core FLOP savings). Full training finished in `1,260.3 s` (`9,360 env-steps/s`, `478.5 MiB` peak VRAM), reaching **`85.94%`** clean eval SR and **`84.38%`** occluded-S2R eval SR (`1.56%` gap!). **NumPy ↔ CUDA parity:** `FP32 max_abs_diff = 7.43e-5`, `BF16 max_abs_diff = 5.45e-3`; CPU NumPy end-to-end latency `0.908 ms` (net only `0.368 ms`, w/ Shield `1.162 ms`); GPU `B=1024` inference `0.490 ms` (`2.09M inf/s`, FP32) / `0.744 ms` (`1.38M inf/s`, BF16).

## Repository Structure

```text
isaac-sweeper-ros2/
├── .github/workflows/
│   └── ci.yml                       # Offline CI (Ubuntu + Python 3.12: py_compile, bash -n, pytest)
├── assets/
│   ├── demo_nav_a_star.gif          # v3.2 autonomous mapping & A* demo (600x338, 108 frames)
│   ├── demo_ros2_closed_loop.gif    # v2 reactive avoidance demo (600x338, 99 frames)
│   └── demo_vision_perception.gif   # Separate perception render (600x338, 99 frames)
├── docs/
│   ├── CODE_REVIEW.md               # Deep repository audit (P0/P1/P2 findings & patches)
│   ├── dwa_benchmark_viewer.html    # Zero-CDN bilingual interactive viewer (DWA + MPPI rollout fans)
│   ├── dwa_local_planner_guide.md   # Chinese DWA guide, Mermaid diagrams & FAQ
│   ├── nav_v3_report.md             # v3.2 measured acceptance report (Chinese)
│   ├── ros2_closed_loop_report.md   # v2 measured acceptance report (Chinese)
│   ├── v3_gpu_benchmark.json        # Measured RTX 5090 GPU 1 v3 dynamic & throughput JSON
│   ├── v4_rl_ppo_benchmark.json     # Measured RTX 5090 GPU 1 v4 4-way & PPO inference JSON
│   ├── v5_sim2real_benchmark.json   # Measured RTX 5090 GPU 1 v5 3-seed & 1,000-ep stress JSON
│   └── v6_multimodal_benchmark.json # Measured RTX 5090 GPU 1 v6 CNN+LiDAR & occlusion JSON
├── src/
│   ├── benchmark_mppi_v3.py         # v3 dynamic pedestrian & RTX 5090 CUDA Graph benchmark
│   ├── benchmark_multimodal_v6.py   # v6 multimodal, 1,000-ep occlusion & BF16/FP32 bench
│   ├── benchmark_planners.py        # 6-scenario Pure Pursuit / DWA / Smoothed+DWA benchmark
│   ├── benchmark_ppo_v4.py          # v4 4-way benchmark (DWA/SmDWA/MPPI/PPO) & GPU timing
│   ├── benchmark_sim2real_v5.py     # v5 clean 8-scene & 1,000-ep Sim-to-Real stress bench
│   ├── benchmark_viewer.py          # Generator for docs/dwa_benchmark_viewer.html
│   ├── dwa_local_planner.py         # Pure-Python DWA local planner & Costmap2D (inflation)
│   ├── dynamic_obstacles.py         # Constant-velocity & ping-pong moving pedestrian models
│   ├── mppi_controller.py           # Vectorized GPU-MPPI (PyTorch CUDA) + NumPy CPU fallback
│   ├── multimodal_nav_policy.py     # Pure-NumPy v6 32x32 CNN + 36-ray LiDAR fusion policy
│   ├── multimodal_weights_v6.npz    # Lightweight exported v6 actor weights (186.5 KB, < 800 KB)
│   ├── path_smoother.py             # Gradient / cubic-spline / hybrid smoother with safe fallback
│   ├── rl_ppo_env.py                # GPU-vectorized 2D dynamic avoidance RL env (B=1024, CUDA)
│   ├── rl_ppo_policy.py             # Pure-NumPy v4/v5 PPO inference policy (zero PyTorch deps)
│   ├── rl_ppo_weights_v4.npz        # Lightweight exported v4 actor weights (93.2 KB, < 500 KB)
│   ├── rl_ppo_weights_v5.npz        # Lightweight exported v5 actor weights (93.4 KB, < 500 KB)
│   ├── safety_shield.py             # Pure-NumPy sub-ms 2D CBF / forward TTC safety filter
│   ├── train_multimodal_v6.py       # PyTorch CUDA BF16 multimodal PPO trainer (.pt outside Git)
│   ├── train_ppo_v4.py              # PyTorch CUDA PPO v4 trainer (.pt saved outside Git)
│   ├── train_ppo_v5.py              # PyTorch CUDA 3-seed CAPS-PPO Sim-to-Real v5 trainer
│   ├── ros2_env.sh.example          # Sanitized environment template (copy to src/ros2_env.sh)
│   ├── ros2_preload.py              # RTLD_GLOBAL preload of bundled ROS2 Humble .so libs
│   ├── ros_nav_sim.py               # Process A (v3.2): PhysX + LiDAR + fixed gimbal HUD
│   ├── nav_planner_node.py          # Process B (v3.2): mapping + BFS costmap + A* + Pure Pursuit
│   ├── ros_sweeper_sim.py           # Process A (v2): PhysX + LiDAR + chase-cam HUD
│   ├── ros_avoid_controller.py      # Process B (v2): reactive avoidance + sim-time recovery
│   ├── run_all_nav_v3.sh            # Orchestrator script for v3.2 (fixed src/ paths)
│   ├── run_all_closed_loop.sh       # Orchestrator script for v2 (fixed src/ paths)
│   ├── report_gen_nav_v3.py         # Markdown report generator for v3.2
│   └── report_gen_v2.py             # Markdown report generator for v2
├── tests/
│   ├── _loader.py                   # Offline AST loader (no Isaac Sim / ROS2 required)
│   ├── test_dwa_local_planner.py    # DWA config/costmap guards, rollout & boundary tests
│   ├── test_dynamic_obstacles.py    # Constant-velocity, ping-pong, bounce & prediction tests
│   ├── test_mppi_controller.py      # MPPI bounds, bimodal guard, parity & viewer v3 tests
│   ├── test_nav_planner.py          # Grid, Log-Odds, costmap, A*, fallback, Pure Pursuit tests
│   ├── test_path_smoother.py        # Inflation decay, smoother & collision-safe fallback tests
│   ├── test_rl_ppo_policy.py        # Pure-NumPy PPO weights, obs rotation, bounds & parity tests
│   ├── test_v5_sim2real_shield.py   # Safety shield, smoothness, perturbation & v5 parity tests
│   ├── test_multimodal_v6.py        # Egocentric grid, NumPy Conv2D, occlusion & v6 parity tests
│   └── test_control_and_geometry.py # sector_min, stuck recovery, sanitize_cmd_vel, drain, ray cast
├── LICENSE                          # MIT License
├── README.md                        # English documentation (this file)
└── README_CN.md                     # Complete Chinese documentation
```

---

## Core Configuration Parameters

| Parameter | Default | File | Physical Meaning |
|---|---|---|---|
| `ROOM` / `HALF` | `8.0` / `4.0` m | `src/ros_nav_sim.py` | Square room span and half-width (`[-4, 4) m`) |
| `BODY_R` / `WHEEL_R` | `0.17` / `0.032` m | `src/ros_nav_sim.py` | Chassis collider radius and drive wheel radius |
| `TRACK` | `0.155` m | `src/ros_nav_sim.py` | Half wheel track (distance from chassis center to wheel) |
| `W_GAIN` | `2.05` | `src/ros_nav_sim.py` | Empirical gain compensating PhysX velocity drive deficit |
| `START` | `(-1.55, -1.20, 90°)` / `(-1.55, 1.30, 0°)` | `ros_nav_sim.py` / `ros_sweeper_sim.py` | Initial spawn pose `(x, y, yaw)` |
| `N_RAYS` / `FOV` / `RANGE_MAX` | `121` / `270°` / `3.5` m | `src/ros_nav_sim.py` | Analytic 2D LiDAR beam count, field of view, max range |
| `CAM_Z` / `CAM_DY` / `CAM_ALPHA` | `2.85` m / `-2.6` m / `0.06` | `src/ros_nav_sim.py` | Fixed south overhead gimbal height, offset, EMA smoothing |
| `RES` / `W × H` / `OX, OY` | `0.05` m / `160 × 160` / `-4.0, -4.0` m | `src/nav_planner_node.py` | Occupancy grid resolution, dimensions, and world origin |
| `LO_OCC` / `LO_FREE` / `LO_CLAMP` | `0.90` / `-0.45` / `2.4` | `src/nav_planner_node.py` | Log-Odds increments for hit/free and saturation bound |
| `R_LETHAL` / `R_SOFT` | `3` (`0.15` m) / `7` (`0.35` m) | `src/nav_planner_node.py` | BFS inflation radii for lethal and soft-cost bands |
| `GOALS` | `[(1.50,1.35), (-1.40,2.30), (-2.30,0.40), (0.60,-1.60)]` | `src/nav_planner_node.py` | Waypoints `G1 → G2 → G3 → DOCK` |
| `V_MAX` / `V_MIN` / `W_MAX` | `0.70` / `0.20` m/s, `1.10` rad/s | `src/nav_planner_node.py` | Navigation linear/angular velocity bounds |
| `LOOKAHEAD` / `GOAL_TOL` / `REPLAN_DT` | `0.45` m / `0.28` m / `0.50` s | `src/nav_planner_node.py` | Pure Pursuit look-ahead, arrival threshold, sim-time replan period |
| `TURN_IN_PLACE_RAD` | `1.2` rad (~68.8°) | `src/nav_planner_node.py` | In-place turn threshold when heading error is large (`P0-08`) |
| `MAX_CMD_V` / `MAX_CMD_W` / `MAX_SPIN_EVENTS` | `0.80` m/s / `1.50` rad/s / `64` | `ros_nav_sim.py` / `ros_sweeper_sim.py` | Sim-side `/cmd_vel` safety clamp and per-frame callback drain limit |
| `V_MAX` / `W_MAX` / `HIST_MAXLEN` (v2) | `0.55` m/s / `1.05` rad/s / `256` | `src/ros_avoid_controller.py` | Reactive controller speed limits and 30 Hz sim-history capacity |
| `WAIT_FIRST_ODOM_S` | `180.0` s | `nav_planner_node.py` / `ros_avoid_controller.py` | Startup timeout waiting for the first `/odom` message (`P0-06`) |
| `ROS_DOMAIN_ID` | `77` | All nodes & scripts | FastDDS domain separating cross-process traffic |

---

## Requirements & Quick Start

### Dependencies
- **Simulation runtime:** NVIDIA Isaac Sim 6.2 (with Isaac Lab 3.0 Python 3.12 env and bundled `isaacsim.ros2.core` Humble runtime), CUDA-capable GPU, `ffmpeg` / `ffprobe` for MP4 encoding, and `psutil==5.9.8` pinned in the Isaac Lab environment.
- **Offline tests only:** Python 3.10+ with `numpy` and `pytest` (verified locally on Python 3.13.9, `numpy 2.3.5`, `pytest 8.4.2`).

### 1. Run Offline Unit Tests (No GPU / Isaac Sim / ROS2 Needed)

```bash
python -m pytest -v tests/
```

All 271 offline tests (plus 2 PyTorch parity checks skipped automatically in CPU-only CI and verified on RTX 5090 GPU 1 with `<= 2e-7` diff) verify pure-algorithm functions from `src/` without initializing `rclpy` or `SimulationApp`, and run automatically on every push/PR in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

```bash
# Run v3 dynamic pedestrian benchmark (GPU CUDA or pure NumPy CPU fallback)
CUDA_VISIBLE_DEVICES=1 python src/benchmark_mppi_v3.py --backend cuda --samples 1024
python src/benchmark_mppi_v3.py --backend numpy --samples 256 --no-scaling

# Run v4 4-way benchmark (DWA / Smoothed+DWA / GPU-MPPI / PPO-RL)
CUDA_VISIBLE_DEVICES=1 python src/benchmark_ppo_v4.py --backend cuda --mppi-samples 1024
```

### 2. Run the Full Simulation Stack

Copy [`src/ros2_env.sh.example`](src/ros2_env.sh.example) to `src/ros2_env.sh` and fill in your local Isaac Sim / Isaac Lab paths (do not commit your local `src/ros2_env.sh`), then use the one-command orchestrator:

```bash
cp src/ros2_env.sh.example src/ros2_env.sh
# edit src/ros2_env.sh with your own ISAACSIM_ROS2_CORE and ISAACLAB_PYTHON paths

bash src/run_all_nav_v3.sh        # v3.2 autonomous mapping + A* (900 frames, auto-picks free GPU)
# or: bash src/run_all_closed_loop.sh  # v2 reactive closed-loop avoidance (600 frames)
```

Or launch both processes manually in separate terminals:

```bash
source src/ros2_env.sh

# Terminal 1 — Process A: Isaac Sim headless physics + LiDAR + HUD renderer
CUDA_VISIBLE_DEVICES=0 "$ISAACLAB_PYTHON" src/ros_nav_sim.py --out ./out --frames 900 --fps 30

# Terminal 2 — Process B: External ROS2 mapping + A* + Pure Pursuit node
"$ISAACLAB_PYTHON" src/nav_planner_node.py ./out

# Optional — encode frames into 30 fps MP4
ffmpeg -y -framerate 30 -i out/frames_main/%06d.png \
  -c:v libx264 -preset medium -pix_fmt yuv420p -b:v 6M \
  out/sweeper_ros2_nav_v3_30fps.mp4
```

For the reactive closed-loop avoidance demo (v2), swap `src/ros_nav_sim.py` / `src/nav_planner_node.py` for `src/ros_sweeper_sim.py` (`--frames 600`) / `src/ros_avoid_controller.py`.

---

## Troubleshooting & Engineering Lessons

1. **Bundled ROS2 fails `dlopen` (`liblibrosidl_runtime_c.so` not found):** Kit ignores `LD_LIBRARY_PATH` for bare library names, and `isaacsim.ros2.bridge`'s fallback concatenates `.../humble/lib` + `librosidl_runtime_c.so` without a slash. *Fix:* call `preload_bundled_ros2("humble")` with `ctypes.RTLD_GLOBAL` **after** `SimulationApp()` and **before** enabling `isaacsim.ros2.bridge` (see `src/ros2_preload.py`).
2. **Offscreen rendering runs at ~0.1× real time (phantom stuck reversals):** A wall-clock timeout fires in open corridors while the robot has barely moved. *Fix:* stamp every message with `frame / fps` simulation time and express all controller timeouts in simulation seconds.
3. **PhysX velocity drive lags commanded speed (~49 % comment / ~52 % ratio):** Check wheel-ground contact first; here wheel rotation and body travel agree (no slip), so `W_GAIN = 2.05` compensates cleanly.
4. **Silent frozen robot or frozen odometry:** Ensure a `UsdPhysics.Scene` prim exists (without it PhysX never steps), and create a **fresh** `UsdGeom.XformCache` per frame instead of caching one before stepping.
5. **PhysX `raycast_closest` returns no hits on this stage:** Analytic 2D ray casting (`laser_scan_analytic`) provides deterministic `sensor_msgs/LaserScan` measurements against walls and furniture AABBs.
6. **Stale goal distance on HUD:** Publishing `/nav_status` behind 25 KB `/map` messages introduces queueing lag. *Fix:* publish `/nav_status` every tick with queue depth `1` and always report the true Euclidean distance.
7. **`psutil` crashes Kit extension manager probes:** Pin `psutil==5.9.8` inside the Isaac Lab Python 3.12 environment (no `sudo` required).
8. **Missing `DejaVuSans-Bold.ttf` on headless Linux:** `ros_nav_sim.py` / `ros_sweeper_sim.py` load `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`; install `fonts-dejavu-core` if HUD rendering raises `OSError` (fallback tracking: `P1-17` in [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md)).
9. **No DDS discovery between processes:** Verify both processes share the exact same `ROS_DOMAIN_ID` and `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, and confirm `ISAACSIM_ROS2_CORE` points to the bundled `isaacsim.ros2.core` directory.

---

## Roadmap

Tracked against [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md):

- [x] **Phase 1 — Reliability & Out-of-Box Fixes (completed except `try/finally` shutdown wrapper):** Fixed `run_all_*.sh` paths and added `src/ros2_env.sh.example` (`P0-01`); added `deque(maxlen=256)` + `reversed(hist)` + `30 s` wall-clock cap (`P0-02`); validated/clamped `/cmd_vel` against `NaN`/`Inf` (`P0-05`); added first-`/odom` timeout (`P0-06`).
- [x] **Phase 2a — Control & Escape Safety (completed):** Bounded DDS callback draining (`P0-03`), start/goal lethal-zone escape fallback (`P0-07`), and in-place Pure Pursuit turn-around for `|α| > 1.2 rad` (`P0-08`).
- [ ] **Phase 2b — Mapping & Planning Quality:** Unify occupancy thresholds; implement true integer Bresenham ray tracing and Euclidean costmap inflation; disallow A\* diagonal corner-cutting; check obstacles ahead of current pose (`plan_pts[idx:idx+12]`).
- [ ] **Phase 3 — Engineering & ROS2 Standardization:** Add `try/finally` shutdown cleanup and `if __name__ == "__main__":` guards; extract shared `sim_common.py` and YAML configuration; adopt `TRANSIENT_LOCAL` QoS for `/map` and publish static `map -> odom` TF.

---

## License & Acknowledgements

- Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 isaac-sweeper-ros2 contributors`).
- Built with NVIDIA Isaac Sim 6.2, Isaac Lab, PhysX, FastDDS, and ROS2 Humble (`isaacsim.ros2.core`).
- The perception preview GIF (`assets/demo_vision_perception.gif`) is shown for reference only; model weights and training code are not included in this repository.
