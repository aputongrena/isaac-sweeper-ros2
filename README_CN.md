<div align="center">

# Isaac Sweeper ROS2

**基于 PhysX 真实差速轮动力学的跨进程 ROS2 自主扫地机器人仿真栈**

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

这是一个**完全在 NVIDIA Isaac Sim 6.2 内用 USD 代码搭建**（无 URDF 导入、无真值作弊）并通过**独立外部 ROS2 进程**经真实 FastDDS 驱动的低成本扫地机器人项目。仓库包含两套完整闭环：

1. **反应式闭环避障（v2）：** `/scan` + `/odom` → 扇区测距避障与仿真时钟卡死脱困 → `/cmd_vel`。
2. **自主建图与导航（v3.2）：** 在线 2D 占据栅格建图 → 距离场膨胀代价图 → 手写 8 邻域 A\* → Pure Pursuit 多目标跟踪与返航停靠。

两套流程均直接复用 Isaac Sim 6.2 / Isaac Lab 内置的 ROS2 **Humble** 运行时（`isaacsim.ros2.core`），**无需系统级安装 ROS2，也无需 `sudo` 权限**。

---

## 演示效果

> **浏览器直达在线演示（免安装）：** [DWA vs Pure Pursuit 离线交互回放器](https://aputongrena.github.io/demos/dwa-viewer/) · [6 算法路径规划实验室](https://aputongrena.github.io/demos/nav-lab/) · [DWA 中文手册与原理指南](docs/dwa_local_planner_guide.md)

| 反应式闭环避障（v2） | 自主建图 + A\* 导航（v3.2） |
| :---: | :---: |
| ![ROS2 closed-loop avoidance](assets/demo_ros2_closed_loop.gif) | ![Autonomous mapping and A* navigation](assets/demo_nav_a_star.gif) |
| `/cmd_vel` → PhysX 差速轮 → `/scan` + `/odom` → 外部 `rclpy` → `/cmd_vel`。**20.00 s 实走 8.44 m**，3 次近距绕障。 | 右上角栅格地图**仅**由 `/scan` 在线构建；绿线为手写 A\* 规划并由 Pure Pursuit 跟踪。**30.00 s 实走 13.92 m，建图 73.1%，4/4 打卡**。 |

![Vision perception (HomeLite-YOLO)](assets/demo_vision_perception.gif)

*独立视觉感知渲染展示（HomeLite-YOLO 模型权重与训练代码不包含在本仓库中）。*

---

## 核心亮点

- **真实刚体动力学：** 基于 `UsdPhysics` 关节链搭建（底盘圆盘 + 左右 `RevoluteJoint` 驱动轮 + 低摩擦前万向轮），全靠 PhysX 积分轮毂力矩驱动，非位姿动画。
- **真正跨进程 DDS：** 仿真端（进程 A）与算法端（进程 B）为**两个独立操作系统进程**，经 `ROS_DOMAIN_ID=77` / `rmw_fastrtps_cpp` 真实收发话题。
- **零真值地图导航：** 进程 B 仅订阅 `/scan` 与 `/odom`，完成建图、膨胀、手写 A\* 规划与 Pure Pursuit 路径跟踪。
- **严格仿真时钟纪律：** `/scan`、`/odom`、`/tf` 头部时间戳全部写入仿真时间（`帧号 / fps`），彻底解决离屏慢速渲染（约 0.1× 实时）引发的假卡死倒车。
- **固定方位角高空云台（v3.2）：** 取消跟随偏航角的机位切换，固定在机器人南侧高空并做 EMA 平滑（`α = 0.06`），无跳切、不穿墙。
- **纯 Python DWA 局部规划器与 6 场景基准：** 零重依赖实现 `src/dwa_local_planner.py`（对齐 `Costmap2D` 接口），在 6 组静态/动态场景下与 `Pure Pursuit` 同动力学对比（`src/benchmark_planners.py`），无碰撞到达率翻倍（`33.3% → 66.7%`），配离线交互 HTML 回放器（`docs/dwa_benchmark_viewer.html` · **[在线演示](https://aputongrena.github.io/demos/dwa-viewer/)**）。
- **Nav2 风格膨胀层 + 路径平滑器：** 为 `Costmap2D` 补充指数衰减膨胀层，新增纯 Python `src/path_smoother.py`（支持 `gradient` / `cubic_spline` / `hybrid` 与高密度防碰撞回退校验），最大曲率降 **`47.8%`**、安全裕度提升近翻倍（**`+0.027 → +0.053 m`**）。
- **v3 动态移动行人 + GPU 批量向量化 MPPI：** 新增恒速/往返行人环境模块（`src/dynamic_obstacles.py`）与双后端 MPPI 采样控制器（`src/mppi_controller.py`：PyTorch CUDA `[B, K, T]` 批量并行采样 + 纯 NumPy CPU 回退，**数值完全一致 `diff=0.0`**，内置结构化避障锚点与全时域双峰防撞保护）。**RTX 5090 GPU 1** 实测动态碰撞率 **`75.0% → 25.0%`**，CUDA Graph 吞吐达 **`675.3M traj-steps/s`**（`K=4096` 较 CPU NumPy 提速 **`13.9×`**）。
- **v4 GPU 并行 PPO 动态避障策略：** 基于 `B=1024` 纯程序化域随机化 GPU 环境（`src/rl_ppo_env.py`、`src/train_ppo_v4.py`，零基准场景泄漏，严格对齐 `v_min=0.0`）训练轻量 Actor-Critic MLP（`64→128→128→2`，Actor `25,090` 参数），导出纯 NumPy 推理模块（`src/rl_ppo_policy.py` + `src/rl_ppo_weights_v4.npz`，仅 **`93.2 KB`** `< 500 KB`）。同台 8 动态行人场景拿下 **`100.0% (8/8)` 无碰撞成功率、`0.0%` 碰撞率、`8.81 s` 平均到达与 `0.315 ms` 单步 CPU 耗时**（RTX 5090 CUDA Graph 单步 `0.015 ms`）。
- **离线单元测试、CI 与深度审查：** 内置可完全脱离 GPU/Isaac/ROS2 运行的 `pytest` 用例（**271 项通过**，2 项 PyTorch 校验在纯 CPU CI 自动跳过）、GitHub Actions 离线 CI（Ubuntu + Python 3.12），以及按 P0/P1/P2 分级的全仓审查报告 [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md)。

---

## 系统架构与 ROS2 数据流

```mermaid
flowchart LR
    subgraph A["进程 A: Isaac Sim 6.2 (无头离屏)"]
        PH["PhysX 关节链 (底盘 + 双驱动轮 + 万向轮)"]
        SC["解析式 2D LiDAR (270 deg, 121 线, 3.5 m)"]
        OD["PhysX 里程计 (仿真时间戳)"]
        CAM["光追相机 + HUD (1280x720, 30 fps)"]
    end

    subgraph DDS["ROS2 Humble / FastDDS (ROS_DOMAIN_ID=77)"]
        T1["/scan (LaserScan)"]
        T2["/odom (Odometry)"]
        T3["/tf (odom -> base_link)"]
        T4["/cmd_vel (Twist)"]
        T5["/plan, /map, /inflated, /nav_status"]
    end

    subgraph B["进程 B: 外部独立 rclpy 节点"]
        AV["反应式避障 (v2: ros_avoid_controller.py)"]
        MP["在线占据栅格 (Log-Odds + 射线更新)"]
        CM["多源 BFS 距离场膨胀代价层"]
        AS["手写 8 邻域 A* 规划器"]
        PP["Pure Pursuit + 四目标状态机"]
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

| 话题 | 消息类型 | 方向 | 队列深度 | 用途说明 |
|---|---|---|:---:|---|
| `/scan` | `sensor_msgs/LaserScan` | A → B | 10 | 270° / 121 线 2D 激光测距（最大 3.5 m） |
| `/odom` | `nav_msgs/Odometry` | A → B | 10 | 真实 PhysX 位姿 + 仿真时间戳 |
| `/tf` | `tf2_msgs/TFMessage` | A → 广播 | 10 | `odom -> base_link` 坐标变换 |
| `/cmd_vel` | `geometry_msgs/Twist` | B → A | 10 | 线速度 `v` 与角速度 `w` 控制指令 |
| `/plan` | `nav_msgs/Path` | B → A (HUD) | 10 | 每次 A\* 重规划发布的全局路径 |
| `/map` | `nav_msgs/OccupancyGrid` | B → A (HUD) | 10 | 在线占据栅格（`-1` 未知 / `0` 空闲 / `100` 占据） |
| `/inflated` | `nav_msgs/OccupancyGrid` | B → A (HUD) | 10 | 膨胀代价层（`0`–`100`） |
| `/nav_status` | `std_msgs/String` (JSON) | B → A (HUD) | 1 | 逐帧目标进度、真实距离、覆盖率与规划耗时 |

---

## 核心技术拆解

### 1. PhysX 差速轮动力学
- 扫地机由代码程序化构建于 USD 场景中（`src/ros_nav_sim.py`、`src/ros_sweeper_sim.py`）：底盘刚体（`1.10 kg`，半径 `0.17 m`）、左右驱动轮（各 `0.09 kg`，半径 `0.032 m`，半轮距 `L = 0.155 m`）、`Y` 轴 `RevoluteJoint` + `DriveAPI("angular")`（`stiffness = 0`、`damping = 900`、`maxForce = 60`），以及低摩擦前部被动万向支撑球（`μ_s = 0.05`、`μ_d = 0.04`）。
- 差速运动学反解将 `Twist(v, w)` 转为左右轮目标角速度：

  $$v_l = v - w \cdot L, \qquad v_r = v + w \cdot L, \qquad \omega_{\text{target}} = \mathrm{deg}\!\left(\frac{v_{\text{wheel}}}{r_{\text{wheel}}} \cdot G_w\right)$$

- 在当前 Isaac Sim 构建中，PhysX 速度驱动的实际稳态转速低于指令值（源码注释记录实测 `8.75°/帧` 对比指令 `16.8°/帧`，轮地接触无打滑）。通过实测标定常增益 `W_GAIN = 2.05` 予以补偿。

### 2. 跨进程 ROS2 Bridge
- 复用内置 `isaacsim.ros2.core` 的 Humble 运行时（`rmw_fastrtps_cpp`，默认 `ROS_DOMAIN_ID=77`）。
- 在启用 `isaacsim.ros2.bridge` 前，由 `src/ros2_preload.py` 调用 `ctypes.RTLD_GLOBAL` 按绝对路径预加载内置 `.so` 动态库（最多 8 轮依赖消解，实测加载 **344 / 348** 个），绕过 Kit 内置裸名 `dlopen` 失效及 `liblibrosidl_runtime_c.so` 路径拼接缺陷。
- 进程 A 发布的所有 `/scan`、`/odom`、`/tf` 均写入仿真时间戳（`帧号 / fps`），进程 B 的全部规划与超时判定只以 `/odom` 仿真时间为时基。

### 3. 实时 2D 占据栅格建图
- 栅格覆盖 `8 m × 8 m` 房间（`[-4.0, 4.0) m`），分辨率 `0.05 m/格`，维护 `160 × 160` 的 `float32` Log-Odds 矩阵。
- 由于该 stage 上 PhysX `raycast_closest` 对全部射线均返回无命中，仿真端使用解析式 2D 射线求交（`laser_scan_analytic`）对四面墙与家具 AABB 计算标准 `LaserScan`。
- 每个新仿真时刻将射线按固定步长采样更新栅格（自由区 `LO_FREE = -0.45`，命中格 `LO_OCC = +0.90`，裁剪范围 `[-2.4, 2.4]`）。*（注：将固定步长升级为标准整数 Bresenham 及统一占据阈值的建议已记录于 [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md)。）*
- 对 `logodds > 0.60` 的占据格做多源 8 邻域 BFS 距离场膨胀：`dist <= 3`（`0.15 m`）为致死区（代价 `100`），`(3, 7]`（`0.15 m`–`0.35 m`）线性衰减为软代价。

### 4. 手写 A\* 多点导航与重规划
- **8 邻域 A\*：** 使用欧氏启发函数 `math.hypot`，屏蔽致死膨胀格与占据格，软代价区叠加惩罚，未知区域允许低优先级穿越（额外代价 `+0.55`），使机器人能探索未扫描走廊。
- **目标回退：** 目标点落入膨胀带或不可达时，在目标周围 `17 × 17` 栅格窗口内寻找最近安全自由格（`dist > R_LETHAL`）重新规划。
- **重规划机制：** 每隔 `REPLAN_DT = 0.50 s` 仿真时间定期重规划，或在路径缺失/前方检测区间被新扫出致死障碍入侵时立即重规划。
- **Pure Pursuit 跟踪：** 选取首个距离 ≥ `LOOKAHEAD = 0.45 m` 的路点计算航向误差 `α`，依偏航与余距平滑减速，顺序打卡 `G1 → G2 → G3 → DOCK`（判定阈值 `< 0.28 m`，不跳点、不将显示距离强制清零）。

---

## 实测指标对比汇总

以下全部数据均严格引自仓库现有验收报告 [`docs/ros2_closed_loop_report.md`](docs/ros2_closed_loop_report.md)、[`docs/nav_v3_report.md`](docs/nav_v3_report.md) 与原 `README.md` 记录。

| 指标 | 反应式闭环避障（v2） | 自主建图与 A\* 导航（v3.2） |
|---|---|---|
| 仿真时长 / 帧数 | 600 帧 / 20.00 s @ 30 fps | 900 帧 / 30.00 s @ 30 fps |
| 墙钟耗时（仿真 / 外部节点） | 184.35 s / 187.49 s | 240.47 s / 243.29 s |
| 驱动模式 | `PHYSX_DIFF_DRIVE` | `PHYSX_DIFF_DRIVE` |
| 行驶里程（仿真端 / `/odom` 累计） | 8.439 m / 8.439 m | 13.916 m / 13.92 m |
| `/scan` 发送 → 接收 | 600 → 599（3.25 → 3.19 Hz） | 900 → 899 |
| `/odom` 发送 → 接收 | 600 → 599（3.25 → 3.19 Hz） | 900 → 899 |
| `/cmd_vel` 发送 → 接收 | 1485 → 300（7.92 → 1.63 Hz） | 3639 → 169 |
| `/plan` / `/map` 发送条数 | — | 53 / 180 |
| `/tf` 广播条数（无本地订阅者） | 600（3.25 Hz） | 900 |
| 近距避障事件 | 3 次（0.45 m → 0.49 m → 0.38 m） | 4 次（0.45 m → 0.57 m → 0.51 m → 0.58 m） |
| 建图覆盖率（已知栅格占比） | — | **73.1 %** |
| A\* 重规划次数 / 单次耗时 | — | 53 次 / 常规 ~3 ms（首帧峰值 25 ms） |
| 目标打卡（`< 0.28 m`） | — | **4 / 4**（`G1 → G2 → G3 → DOCK`） |
| 各目标到点距离（m） | — | `[0.27, 0.27, 0.27, 0.11]` |
| 末态位姿 `(x, y, yaw)` | `(-3.464, -1.396, 32.56°)` | `(0.517, -1.674, 17.75°)` |
| 成片视频参数 | 1280×720，30 fps，5.86 Mbps | 1280×720，30 fps，5.91 Mbps |

> **关于 `/cmd_vel` 接收条数低于发送条数：** 进程 A 每物理步取最新一条 `Twist`（离屏渲染约 3 Hz 观测频率）。早期 v3.2 实测中 5 个订阅共用单次 `spin_once(timeout_sec=0.0)` 进一步放大了回调竞争；当前源码已落地有界回调排干（`drain_callbacks`，`P0-03`）与速度安全限幅（`sanitize_cmd_vel`，`P0-05`）。  
> **v1 对比基线：** 在修复仿真时钟与驱动增益前，墙钟超时会在空旷走廊误触发倒车，20 s 仅行驶 `1.69 m`。

### v3.2 近距避障事件明细（`/scan` front < 0.60 m）

| 仿真时刻 | 位置 `(x, y)` | 前向距离 | 场景说明 | 避障行为 |
|---|---|---|---|---|
| `t ≈ 5.0 s` | `(+0.22, +0.48)` | `0.45 m` | 茶几西南角 | 新扫出桌面侵入前沿 → 立即重规划绕行 |
| `t ≈ 9.0 s` | `(+1.37, +1.56)` | `0.57 m` | 茶几与单人椅间 1.25 m 走廊（G1） | 左右均在 0.6 m 内，Pure Pursuit 保向穿缝 |
| `t ≈ 13.0 s` | `(-0.50, +2.17)` | `0.51 m` | 茶几北侧 / 沙发前走廊 | 沿平直段微调航向通过 |
| `t ≈ 16.0 s` | `(-1.66, +2.10)` | `0.58 m` | 茶几西北角（前往 G3） | 原路径被挡 → 重规划沿西侧绕行 |

---

### Pure Pursuit vs DWA 局部规划（6 场景离线基准）

本地复现：`python src/benchmark_planners.py`；交互逐帧回放：**[DWA 在线回放器](https://aputongrena.github.io/demos/dwa-viewer/)**（[本地单文件 HTML](docs/dwa_benchmark_viewer.html)、[中文指南](docs/dwa_local_planner_guide.md)）：

| 规划器 | 到达率 | 无碰撞到达率 | 碰撞场景 | 最小净距（最差 / 均值） | 平均耗时 (ms) | 平滑度 (rad/s²) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `Pure Pursuit` | `100.0% (6/6)` | `33.3% (2/6)` | `4 / 6` | `-0.410 / -0.099 m` | `0.010` | `0.135` |
| **`DWA`** | `66.7% (4/6)` | **`66.7% (4/6)`** | **`2 / 6`** | **`-0.187 / +0.027 m`** | `11.830` | `0.330` |

### v3 动态行人场景实测：DWA vs 平滑+DWA vs GPU-MPPI（RTX 5090 GPU 1）

在 **`lab5090` RTX 5090 GPU 1（`CUDA_VISIBLE_DEVICES=1`，PyTorch `2.11.0+cu128`，CUDA `12.8`）** 上实测 8 个动态行人场景（恒速/往返/迎面/交叉/家具走廊；仅使用瞬时速度做因果恒速预测，无未来轨迹偷看）。原始报告：[`docs/v3_gpu_benchmark.json`](docs/v3_gpu_benchmark.json) · 双语离线交互回放（含 MPPI 采样束与动态速度箭头）：**[在线演示](https://aputongrena.github.io/demos/dwa-viewer/)**。

| 方案 | 成功率（无碰到达） | 到达率 | 碰撞率 | 平均到达时间（全部/成功, s） | 平滑度 (rad/s²) | 最小净距（最差/均值, m） | 单拍耗时（均值/P95, ms） |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `DWA` | `12.5% (1/8)` | `87.5% (7/8)` | `75.0% (6/8)` | `15.18 / 11.30` | `0.359` | `-0.351 / -0.121` | `8.546 / 10.805` |
| `Smoothed + DWA` | `25.0% (2/8)` | `87.5% (7/8)` | `62.5% (5/8)` | `14.86 / 15.20` | `0.304` | `-0.363 / -0.109` | `10.438 / 13.447` |
| `GPU-MPPI no-vel (1024)` *(无速度消融)* | `50.0% (4/8)` | `87.5% (7/8)` | `37.5% (3/8)` | `15.55 / 15.90` | `0.534` | `-0.347 / -0.009` | `38.376 / 38.659` |
| **`GPU-MPPI (1024)`** | **`75.0% (6/8)`** | **`100.0% (8/8)`** | **`25.0% (2/8)`** | **`10.41 / 9.93`** | `0.527` | **`-0.349 / +0.158`** | `40.609 / 39.944` *(eager)* |

> **NumPy ↔ CUDA 数值一致性：** `numpy=[0.227737, -0.107216]` vs `cuda=[0.227737, -0.107216]`（`diff_v=0.0`，`diff_w=0.0`）。剩余 2 次碰撞（`ped_headon_constvel`、`crowd_weave_3ped`）源于禁止倒车约束（`v_min = 0.0`）。

#### RTX 5090 GPU 1 单环境采样规模基准（`B=1, T=20`，CUDA Graph vs Eager vs CPU NumPy）

| Rollouts (`K`) | CUDA Graph (ms) | Graph P95 (ms) | 吞吐 (steps/s) | 轨迹步吞吐 (traj-steps/s) | Eager (ms) | CPU NumPy (ms) | 加速比 (vs CPU) | 峰值显存 (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `256` | **`3.713`** | `3.686` | `269.4` | `1,379,072` | `38.01` | `8.22` | `2.2×` | `24.97` |
| `1024` | **`3.598`** | `3.582` | `277.9` | `5,691,896` | `38.24` | `17.25` | `4.8×` | `33.95` |
| `4096` | **`3.710`** | `3.696` | `269.5` | `22,081,048` | `38.45` | `51.68` | **`13.9×`** | `45.49` |

> **为何 Eager 恒为 ~38 ms？** 定位发现 20 步 Python eager 循环发起约 700 个小算子，在 2,048× 负载跨度下撞上宿主发射瓶颈；接入 **CUDA Graph 单次发射** 后延迟直降 **10.2–10.6×**。

#### 批量多环境压力吞吐基准（CUDA Graph，`T=20`）

| 并行环境 (`B`) | Rollouts (`K`) | CUDA Graph (ms) | 环境步吞吐 (steps/s) | 轨迹步吞吐 (traj-steps/s) | 峰值显存 (MiB) |
|---:|---:|---:|---:|---:|---:|
| `256` | `256` | `4.730` | **`54,120.3`** | `277,095,744` | `138.32` |
| `512` | `1024` | `15.527` | `32,975.5` | **`675,339,157`** | `681.08` |
| `128` | `4096` | `15.610` | `8,199.7` | `671,721,443` | `705.25` |

### v4 四方同台基准实测：DWA vs 平滑+DWA vs GPU-MPPI vs PPO-RL（RTX 5090 GPU 1）

在 **`lab5090` RTX 5090 GPU 1（`CUDA_VISIBLE_DEVICES=1`，PyTorch `2.11.0+cu128`，CUDA `12.8`）** 上基于 `B=1024` 纯程序化域随机化环境训练（5 类随机原型：横穿走廊、迎面/超车、多人混合穿行、急转 L/S 弯、随机家具房间；训练期间绝不接触 8 个评估基准场景坐标）。四方共享完全相同的 8 个动态行人场景、差速轮动力学与 `v_min = 0.0` 非倒车边界。原始数据：[`docs/v4_rl_ppo_benchmark.json`](docs/v4_rl_ppo_benchmark.json) · 轻量化权重：`src/rl_ppo_weights_v4.npz`（`95,399 B` / `93.2 KB`，纯 NumPy 零 PyTorch 推理）。

| 方案 | 成功率（无碰到达） | 到达率 | 碰撞率 | 平均到达时间（全部/成功, s） | 平滑度 (rad/s²) | 最小净距（最差/均值, m） | 单拍耗时（均值/P95, ms） |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `DWA` | `12.5% (1/8)` | `87.5% (7/8)` | `75.0% (6/8)` | `15.18 / 11.30` | `0.359` | `-0.351 / -0.121` | `8.369 / 10.715` |
| `Smoothed + DWA` | `25.0% (2/8)` | `87.5% (7/8)` | `62.5% (5/8)` | `14.86 / 15.20` | `0.304` | `-0.363 / -0.109` | `10.374 / 13.360` |
| `GPU-MPPI (1024)` | `75.0% (6/8)` | `100.0% (8/8)` | `25.0% (2/8)` | `10.41 / 9.93` | `0.527` | `-0.349 / +0.158` | `39.698 / 39.248` *(eager)* |
| **`PPO-RL (v4)`** | **`100.0% (8/8)`** | **`100.0% (8/8)`** | **`0.0% (0/8)`** | **`8.81 / 8.81`** | `1.144` | **`+0.054 / +0.551`** | **`0.315 / 0.324`** *(CPU NumPy)* |
| `PPO-RL raw-path (v4)` *(无平滑消融)* | `100.0% (8/8)` | `100.0% (8/8)` | `0.0% (0/8)` | `8.78 / 8.78` | `1.148` | `+0.053 / +0.545` | `0.306 / 0.315` *(CPU NumPy)* |

> **训练摘要与如实权衡：** 共训练 **`7,995,392`** env-steps（`244` 次更新），耗时 **`188.0 s`**，吞吐 **`42,534 env-steps/s`**，峰值显存 **`60.1 MiB`**；第 `210` 次更新（`6.88M` 步）在 256 个留出随机化验证环境上取得最佳无碰成功率 **`86.72%`**（超时率 `0.0%`，平均最小净距 `+0.467 m`）。在不允许倒车（`v_min = 0.0`）的前提下，PPO-RL 通过提前大弧度主动绕行（平均轨迹长 `5.62 m` vs MPPI `4.73 m`），一举攻克 `ped_headon_constvel`（`+0.92 m`）与 `crowd_weave_3ped`（`+0.53 m`）；代价是转向响应更激进（平滑度 `1.144 rad/s²` vs MPPI `0.527` / 平滑+DWA `0.304`）。**NumPy ↔ CUDA 一致性：** `abs_diff_raw = 2e-7`，`abs_diff_v = 1e-7`，`abs_diff_w = 0.0`。

#### PPO-RL (v4) 策略推理耗时实测（RTX 5090 GPU 1 vs 纯 NumPy CPU）

| 后端 / 批量（`B`） | Eager (ms) | CUDA Graph (ms) | P95 (ms) | 吞吐 (inf/s) | 峰值显存 (MiB) |
|---|---:|---:|---:|---:|---:|
| CPU NumPy（`B=1`，含 36 线激光端到端 `compute_cmd`） | `0.2871` | — | `0.2939` | `3,483` | — |
| CPU NumPy（`B=1`，纯 MLP 前向） | `0.0108` | — | `0.0107` | `93,023` | — |
| PyTorch CUDA（`B=1`） | `0.1145` | **`0.0150`** | `0.0153` | `66,812` | `27.47` |
| PyTorch CUDA（`B=64`） | `0.1353` | `0.0227` | `0.0231` | `2,821,479` | `45.80` |
| PyTorch CUDA（`B=256`） | `0.1340` | `0.0248` | `0.0251` | `10,331,459` | `55.16` |
| PyTorch CUDA（`B=1024`） | `0.1299` | **`0.0245`** | `0.0250` | **`41,772,512`** | `74.36` |

### v5 3 种子 Sim-to-Real 平滑 PPO + 轻量 2D CBF/TTC 安全护盾（RTX 5090 GPU 1）

在 **`lab5090` RTX 5090 GPU 1（`CUDA_VISIBLE_DEVICES=1`）** 上使用 **3 个独立随机种子（`42, 100, 2027`）× `13,762,560` env-steps（`420` 轮，`B=1024`）** 训练。环境完全基于程序化域随机化并注入 Sim-to-Real 物理扰动（激光噪声 `0.02–0.05 m`、丢点 `5%–15%`、轮速打滑 `±10%–15%`、`0–2` 拍控制延迟、行人速度观测噪声 `0.03–0.08 m/s`，绝不泄漏 8 个基准场景坐标），同时结合 **CAPS-T/S** 确定性平滑正则与纯 NumPy 亚毫秒级 **2D CBF / 前向 TTC 安全护盾**。原始数据：[`docs/v5_sim2real_benchmark.json`](docs/v5_sim2real_benchmark.json) · 权重：`src/rl_ppo_weights_v5.npz`（`95,670 B` / `93.4 KB`，`seed=100`，`< 500 KB`）。

#### 测试 A：干净 8 动态行人基准

| 方案 | 成功率（无碰） | 碰撞率 | 到达时间(s) | 平滑度(rad/s²) | 最小净距（最差/均值, m） | 护盾介入率 | 单拍耗时(ms) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| `DWA` | `12.5%` | `75.0%` | `15.18` | `0.359` | `-0.351 / -0.121` | `0.00%` | `8.459` |
| `Smoothed + DWA` | `25.0%` | `62.5%` | `14.86` | `0.304` | `-0.363 / -0.109` | `0.00%` | `10.520` |
| `GPU-MPPI (1024)` | `75.0%` | `25.0%` | `10.41` | `0.527` | `-0.349 / +0.158` | `0.00%` | `40.619` *(eager)* |
| `PPO-v4` | `100.0%` | `0.0%` | `8.81` | `1.144` | `+0.054 / +0.551` | `0.00%` | `0.316` |
| `PPO-v5 (3-seed mean±std)` | `91.7±14.4%` | `4.2±7.2%` | `9.43±1.35` | **`0.327±0.014`** | `+0.041 / +0.494` | `0.00%` | `0.310` |
| **`PPO-v5 (best, seed=100)`** | **`100.0% (8/8)`** | **`0.0%`** | `9.05` | **`0.326`** | **`+0.230 / +0.552`** | `0.00%` | **`0.313`** |
| **`PPO-v5 + Shield`** | **`100.0% (8/8)`** | **`0.0%`** | `9.20` | **`0.326`** | **`+0.278 / +0.546`** | **`2.17%`** | **`0.727`** |

> **3 种子训练汇总（总耗时 `1,372.2 s`）：** 吞吐 **`30,340 ± 174 env-steps/s`**，峰值显存 **`79.39 ± 0.00 MiB`**。留出干净验证集成功率 **`81.12 ± 4.31%`**（平滑度 `0.364 ± 0.013 rad/s²`）；严苛扰动验证集 **`77.60 ± 2.15%`**（`0.459 ± 0.026 rad/s²`）。在 8 场景上 `PPO-v5` 比 `PPO-v4` **平滑 3.5 倍**（`0.326` vs `1.144`）、优于 `GPU-MPPI`（`0.527`），最差净距提升 **4.3 倍**（`+0.054 → +0.230 m`，加护盾达 **`+0.278 m`**），护盾介入率仅 **`2.17%`**（同条件 `PPO-v4` 为 `21.50%`，少 **10 倍**）。**NumPy ↔ CUDA 一致性：** `abs_diff_raw = 5.96e-8`（批量最大 `4.77e-7`），`abs_diff_v = 0.0`，`abs_diff_w = 5.96e-8`。

#### 测试 B：1,000 局严苛 Sim-to-Real 扰动压测

每局同时叠加 `0.035 m` 激光噪声 + `10%` 随机丢点 + `±12%` 轮速打滑 + `1` 拍控制延迟 + `0.04 m/s` 行人速度观测噪声（策略与护盾共用同一含噪观测，无真值偷看）：

| 方案 | 成功率(%) | 碰撞率(%) | 超时率(%) | 平滑度(rad/s²) | 最小净距（P5 / 均值, m） | 护盾介入率 | 单拍耗时(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PPO-v4` | `83.90%` | `15.60%` | `0.50%` | `0.938` | `-0.193 / +0.400` | `0.00%` | `0.292` |
| `PPO-v5 (3-seed mean±std)` | `76.90±2.35%` | `22.03±2.35%` | `1.07±0.06%` | **`0.404±0.012`** | `-0.255 / +0.356` | `0.00%` | `0.290` |
| `PPO-v5 (best, seed=100)` | `77.00%` | `22.00%` | `1.00%` | **`0.409`** | `-0.264 / +0.373` | `0.00%` | `0.291` |
| **`PPO-v5 + Shield`** | **`83.40%`** | **`13.00%`** | `3.60%` | **`0.433`** | `-0.234 / +0.406` | **`11.72%`** | `0.746` |
| `PPO-v4 + Shield` *(对照消融)* | `87.40%` | `11.10%` | `1.50%` | `0.948` | `-0.201 / +0.429` | `8.87%` | `0.739` |

> **如实权衡：** 强平滑约束在突发丢点 + 1 拍延迟下略微降低了裸策略的激进闪避率（`77.0%` vs `83.9%`）；包裹仅 `0.24 ms` 的纯 NumPy 2D CBF/TTC 安全护盾后，`PPO-v5` 碰撞率直降 **`-9.0%`**（`22.0% → 13.0%`，优于裸 `PPO-v4` 的 `15.6%`），同时维持 **`0.433 rad/s²`** 高平滑度（比 `v4` 平滑 **2.2 倍**）。

### v6 多模态端到端策略：局部 32×32 CNN + 36 线激光 + BF16（RTX 5090 GPU 1）

在 **`lab5090` RTX 5090 GPU 1（`CUDA_VISIBLE_DEVICES=1`）** 上开启 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` 训练 **`11,796,480` env-steps（`480` 轮，`B=1024, T=24`）**。输入由机器人中心航向对齐的 `32×32×2` 双通道局部占据栅格（通道 0：静态障碍；通道 1：动态行人因果恒速预测轨迹热力图）经 3 层 Strided Conv2D（`2→16→32→48`）+ GlobalAvgPool（含零参数左右极性差）与 `46` 维激光/目标/速度 MLP 融合输出平滑速度（Actor `50,402` 参数，纯 NumPy `src/multimodal_weights_v6.npz` = **`190,963 B` / `186.5 KB`**，`< 800 KB`）。原始数据：[`docs/v6_multimodal_benchmark.json`](docs/v6_multimodal_benchmark.json)。

#### 干净 8 场景 & 1,000 局严苛扰动 + 60° 激光扇区遮挡压测

| 评估维度 | 方案 | 成功率(%) | 碰撞率(%) | 到达时间(s) | 平滑度(rad/s²) | 最小净距（最差或P5 / 均值, m） | 护盾介入率 | 单拍耗时(ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 干净 8 场景 | `PPO-v5 (vector)` | `100.0%` | `0.0%` | `9.05` | `0.326` | `+0.230 / +0.552` | `0.00%` | **`0.316`** |
| 干净 8 场景 | **`PPO-v6 (CNN+LiDAR)`** | **`100.0%`** | **`0.0%`** | **`8.90`** | **`0.323`** | `+0.246 /` **`+0.575`** | `0.00%` | `1.018` |
| 干净 8 场景 | **`PPO-v6 + Shield`** | **`100.0%`** | **`0.0%`** | `9.00` | **`0.324`** | **`+0.247`** `/ +0.561` | **`1.25%`** | `1.418` |
| 1,000 局遮挡压测 | `PPO-v5 (vector)` | `77.30%` | `21.20%` | — | `0.425` | `-0.255 / +0.388` | `0.00%` | **`0.295`** |
| 1,000 局遮挡压测 | `PPO-v6 (CNN+LiDAR)` | `78.30%` | `20.80%` | — | **`0.378`** | `-0.232 / +0.418` | `0.00%` | `1.103` |
| 1,000 局遮挡压测 | **`PPO-v6 + Shield`** | **`84.70%`** | **`12.20%`** | — | `0.403` | **`-0.208 / +0.449`** | **`10.72%`** | `1.570` |

#### 抗激光丢点与连续盲区消融（每档 300 局共享场景）

| 遮挡条件 | `PPO-v5` 成功率 / 碰撞率 / 平滑度 | **`PPO-v6` 成功率 / 碰撞率 / 平滑度** | v6 优势 |
|---|---:|---:|---:|
| 干净激光（`0%` 丢点、`0°` 盲区） | `77.00% / 21.00% / 0.333` | **`83.67% / 14.67% / 0.346`** | **`+6.67%` SR, `-6.33%` col** |
| `15%` 丢点 + `60°` 盲区 | `78.00% / 21.33% / 0.423` | **`80.67% / 18.33% / 0.375`** | **`+2.67%` SR, `-3.00%` col** |
| `30%` 丢点 + `90°` 盲区 | `75.00% / 24.00% / 0.443` | **`80.67% / 18.67% / 0.383`** | **`+5.67%` SR, `-5.33%` col** |

> **BF16 vs FP32 实测与数值一致性（RTX 5090 GPU 1，`B=4096` 训练步）：** `FP32 = 6.738 ms`（`607,870/s`，`423.9 MiB`）vs `BF16 = 9.223 ms`（`444,100/s`，**`272.9 MiB` — 省显存 `35.6%`**；因 50K 轻量 CNN 上 autocast 类型转换开销高于张量核心收益，吞吐为 `0.73×`）。全程训练耗时 `1,260.3 s`（`9,360 env-steps/s`，峰值显存 `478.5 MiB`），留出干净集达 **`85.94%`**、遮挡扰动集达 **`84.38%`**（仅掉点 **`1.56%`**）。**NumPy ↔ CUDA 一致性：** `FP32 max_abs_diff = 7.43e-5`、`BF16 max_abs_diff = 5.45e-3`；CPU NumPy 端到端耗时 `0.908 ms`（纯网络 `0.368 ms`，含护盾 `1.162 ms`）；GPU `B=1024` 推理 `0.490 ms`（`2.09M inf/s`, FP32）/ `0.744 ms`（`1.38M inf/s`, BF16）。

## 仓库目录结构

```text
isaac-sweeper-ros2/
├── .github/workflows/
│   └── ci.yml                       # 离线 CI（Ubuntu + Python 3.12: py_compile、bash -n、pytest）
├── assets/
│   ├── demo_nav_a_star.gif          # v3.2 自主建图与 A* 演示 GIF (600x338, 108 帧)
│   ├── demo_ros2_closed_loop.gif    # v2 反应式避障演示 GIF (600x338, 99 帧)
│   └── demo_vision_perception.gif   # 独立视觉感知渲染 GIF (600x338, 99 帧)
├── docs/
│   ├── CODE_REVIEW.md               # 全仓深度审查报告（P0/P1/P2 分级与建议代码）
│   ├── dwa_benchmark_viewer.html    # 零外链双语交互回放器（DWA + 动态行人 + MPPI 采样束）
│   ├── dwa_local_planner_guide.md   # DWA 中文手册、Mermaid 原理图与 FAQ
│   ├── nav_v3_report.md             # v3.2 实测验收报告
│   ├── ros2_closed_loop_report.md   # v2 实测验收报告
│   ├── v3_gpu_benchmark.json        # RTX 5090 GPU 1 v3 动态与吞吐实测数据 JSON
│   ├── v4_rl_ppo_benchmark.json     # RTX 5090 GPU 1 v4 四方同台与推理耗时实测 JSON
│   ├── v5_sim2real_benchmark.json   # RTX 5090 GPU 1 v5 3 种子与 1,000 局扰动实测 JSON
│   └── v6_multimodal_benchmark.json # RTX 5090 GPU 1 v6 CNN+激光与遮挡消融实测 JSON
├── src/
│   ├── benchmark_mppi_v3.py         # v3 动态行人对比与 RTX 5090 CUDA Graph 吞吐基准
│   ├── benchmark_multimodal_v6.py   # v6 多模态、1,000 局遮挡压测与 BF16/FP32 基准
│   ├── benchmark_planners.py        # 6 场景 Pure Pursuit / DWA / Smoothed+DWA 对比基准
│   ├── benchmark_ppo_v4.py          # v4 四方同台基准（DWA/SmDWA/MPPI/PPO）与 GPU 推理测速
│   ├── benchmark_sim2real_v5.py     # v5 干净 8 场景与 1,000 局严苛扰动压测脚本
│   ├── benchmark_viewer.py          # docs/dwa_benchmark_viewer.html 生成器
│   ├── dwa_local_planner.py         # 纯 Python DWA 局部规划器与膨胀层 Costmap2D
│   ├── dynamic_obstacles.py         # 恒速/往返动态行人环境建模
│   ├── mppi_controller.py           # GPU 批量向量化 MPPI（PyTorch CUDA）+ NumPy 回退
│   ├── multimodal_nav_policy.py     # 纯 NumPy v6 32×32 CNN + 36 线激光融合策略
│   ├── multimodal_weights_v6.npz    # 轻量化导出 v6 Actor 权重（186.5 KB，< 800 KB）
│   ├── path_smoother.py             # 梯度/样条/混合路径平滑器与防碰撞回退
│   ├── rl_ppo_env.py                # GPU 向量化 2D 动态避障训练环境（B=1024，CUDA）
│   ├── rl_ppo_policy.py             # 纯 NumPy v4/v5 PPO 推理策略（零 PyTorch 依赖）
│   ├── rl_ppo_weights_v4.npz        # 轻量化导出 v4 Actor 权重（93.2 KB，< 500 KB）
│   ├── rl_ppo_weights_v5.npz        # 轻量化导出 v5 Actor 权重（93.4 KB，< 500 KB）
│   ├── safety_shield.py             # 纯 NumPy 亚毫秒级 2D CBF / 前向 TTC 安全护盾
│   ├── train_multimodal_v6.py       # PyTorch CUDA BF16 多模态 PPO 训练脚本（.pt 在仓库外）
│   ├── train_ppo_v4.py              # PyTorch CUDA PPO v4 训练脚本（.pt 保存在仓库外）
│   ├── train_ppo_v5.py              # PyTorch CUDA 3 种子 CAPS-PPO Sim-to-Real 训练脚本
│   ├── ros2_env.sh.example          # 脱敏环境配置模板（复制为 src/ros2_env.sh 使用）
│   ├── ros2_preload.py              # 内置 ROS2 Humble 动态库 RTLD_GLOBAL 预加载
│   ├── ros_nav_sim.py               # 进程 A (v3.2)：PhysX + LiDAR + 固定云台 HUD
│   ├── nav_planner_node.py          # 进程 B (v3.2)：建图 + BFS 代价图 + A* + Pure Pursuit
│   ├── ros_sweeper_sim.py           # 进程 A (v2)：PhysX + LiDAR + 跟随式机位 HUD
│   ├── ros_avoid_controller.py      # 进程 B (v2)：反应式避障 + 仿真时钟脱困
│   ├── run_all_nav_v3.sh            # v3.2 后台编排脚本（已修正 src/ 路径）
│   ├── run_all_closed_loop.sh       # v2 后台编排脚本（已修正 src/ 路径）
│   ├── report_gen_nav_v3.py         # v3.2 验收报告生成脚本
│   └── report_gen_v2.py             # v2 验收报告生成脚本
├── tests/
│   ├── _loader.py                   # 离线 AST 提取加载器（无需 Isaac Sim / ROS2）
│   ├── test_dwa_local_planner.py    # DWA 参数/代价图防护、前向采样与极端边界测试
│   ├── test_dynamic_obstacles.py    # 恒速/往返行人、弹性反弹与因果外推测试
│   ├── test_mppi_controller.py      # MPPI 边界、双峰防撞锚点、一致性与双语页面测试
│   ├── test_nav_planner.py          # 坐标、Log-Odds、代价图、A*、逃脱回退、Pure Pursuit 测试
│   ├── test_path_smoother.py        # 膨胀衰减、路径平滑与防碰撞回退测试
│   ├── test_rl_ppo_policy.py        # 纯 NumPy PPO 权重、坐标旋转、边界裁剪与一致性测试
│   ├── test_v5_sim2real_shield.py   # 安全护盾、平滑度、扰动鲁棒性与 v5 一致性测试
│   ├── test_multimodal_v6.py        # 局部栅格、纯 NumPy Conv2D、遮挡与 v6 一致性测试
│   └── test_control_and_geometry.py # 扇区测距、卡死窗口、速度限幅、回调排干与射线测试
├── LICENSE                          # MIT 开源协议
├── README.md                        # 英文主文档
└── README_CN.md                     # 中文完整版文档（本文件）
```

---

## 核心配置参数表

| 参数名 | 默认值 | 所在文件 | 物理含义 |
|---|---|---|---|
| `ROOM` / `HALF` | `8.0` / `4.0` m | `src/ros_nav_sim.py` | 方形房间边长与半宽（`[-4, 4) m`） |
| `BODY_R` / `WHEEL_R` | `0.17` / `0.032` m | `src/ros_nav_sim.py` | 底盘碰撞半径与驱动轮半径 |
| `TRACK` | `0.155` m | `src/ros_nav_sim.py` | 半轮距（轮心到底盘中心 Y 偏移） |
| `W_GAIN` | `2.05` | `src/ros_nav_sim.py` | 补偿 PhysX 速度驱动稳态偏低的标定增益 |
| `START` | `(-1.55, -1.20, 90°)` / `(-1.55, 1.30, 0°)` | `ros_nav_sim.py` / `ros_sweeper_sim.py` | 初始出生位姿 `(x, y, yaw)` |
| `N_RAYS` / `FOV` / `RANGE_MAX` | `121` / `270°` / `3.5` m | `src/ros_nav_sim.py` | 解析式 2D LiDAR 线数、视场角与最大量程 |
| `CAM_Z` / `CAM_DY` / `CAM_ALPHA` | `2.85` m / `-2.6` m / `0.06` | `src/ros_nav_sim.py` | 固定南侧高空云台高度、偏距与 EMA 平滑系数 |
| `RES` / `W × H` / `OX, OY` | `0.05` m / `160 × 160` / `-4.0, -4.0` m | `src/nav_planner_node.py` | 占据栅格分辨率、尺寸与世界原点 |
| `LO_OCC` / `LO_FREE` / `LO_CLAMP` | `0.90` / `-0.45` / `2.4` | `src/nav_planner_node.py` | 命中/自由 Log-Odds 增量及裁剪上下限 |
| `R_LETHAL` / `R_SOFT` | `3`（`0.15` m）/ `7`（`0.35` m） | `src/nav_planner_node.py` | BFS 致死膨胀与软代价膨胀半径 |
| `GOALS` | `[(1.50,1.35), (-1.40,2.30), (-2.30,0.40), (0.60,-1.60)]` | `src/nav_planner_node.py` | 四目标航点序列 `G1 → G2 → G3 → DOCK` |
| `V_MAX` / `V_MIN` / `W_MAX` | `0.70` / `0.20` m/s，`1.10` rad/s | `src/nav_planner_node.py` | 导航线速度上下限与角速度上限 |
| `LOOKAHEAD` / `GOAL_TOL` / `REPLAN_DT` | `0.45` m / `0.28` m / `0.50` s | `src/nav_planner_node.py` | 前瞻距离、到点判定阈值、仿真重规划周期 |
| `TURN_IN_PLACE_RAD` | `1.2` rad（约 68.8°） | `src/nav_planner_node.py` | 大航向偏差原地转向保护阈值（`P0-08`） |
| `MAX_CMD_V` / `MAX_CMD_W` / `MAX_SPIN_EVENTS` | `0.80` m/s / `1.50` rad/s / `64` | `ros_nav_sim.py` / `ros_sweeper_sim.py` | 仿真端 `/cmd_vel` 安全限幅与单步回调排干上限 |
| `V_MAX` / `W_MAX` / `HIST_MAXLEN`（v2） | `0.55` m/s / `1.05` rad/s / `256` | `src/ros_avoid_controller.py` | 反应式控制器速度上限与 30 Hz 仿真历史队列容量 |
| `WAIT_FIRST_ODOM_S` | `180.0` s | `nav_planner_node.py` / `ros_avoid_controller.py` | 等待首帧 `/odom` 的启动超时上限（`P0-06`） |
| `ROS_DOMAIN_ID` | `77` | 各节点与脚本 | FastDDS 跨进程通信隔离域 ID |

---

## 环境依赖与复现启动步骤

### 环境依赖
- **完整仿真运行：** NVIDIA Isaac Sim 6.2（Isaac Lab 3.0 Python 3.12 环境及内置 `isaacsim.ros2.core` Humble 运行时）、支持 CUDA 的 GPU、`ffmpeg` / `ffprobe`，并在 Isaac Lab 环境中锁定 `psutil==5.9.8`。
- **仅运行离线单元测试：** Python 3.10+、`numpy`、`pytest`（已在 Python 3.13.9 / `numpy 2.3.5` / `pytest 8.4.2` 本地验证通过）。

### 1. 运行离线单元测试（无需 GPU / Isaac Sim / ROS2）

```bash
python -m pytest -v tests/
```

共 **271 条离线通过**（另 2 条 PyTorch 数值一致性测试在纯 CPU CI 自动跳过，已在 RTX 5090 GPU 1 实测误差 `<= 2e-7`），直接验证 `src/` 中的真实纯算法函数，不启动 `rclpy` 与 `SimulationApp`，并由 [`.github/workflows/ci.yml`](.github/workflows/ci.yml) 在每次 push / PR 时自动运行。

```bash
# 运行 v3 动态行人基准（RTX 5090 GPU 1 或纯 NumPy CPU 回退）
CUDA_VISIBLE_DEVICES=1 python src/benchmark_mppi_v3.py --backend cuda --samples 1024
python src/benchmark_mppi_v3.py --backend numpy --samples 256 --no-scaling

# 运行 v4 四方同台基准（DWA / Smoothed+DWA / GPU-MPPI / PPO-RL）
CUDA_VISIBLE_DEVICES=1 python src/benchmark_ppo_v4.py --backend cuda --mppi-samples 1024
```

### 2. 启动仿真与导航

将 [`src/ros2_env.sh.example`](src/ros2_env.sh.example) 复制为 `src/ros2_env.sh` 并填入本机 Isaac Sim / Isaac Lab 路径（请勿提交包含本地路径的 `src/ros2_env.sh`），随后即可一键启动：

```bash
cp src/ros2_env.sh.example src/ros2_env.sh
# 编辑 src/ros2_env.sh，填入真实的 ISAACSIM_ROS2_CORE 与 ISAACLAB_PYTHON

bash src/run_all_nav_v3.sh        # v3.2 自主建图与 A*（900 帧，自动选空闲 GPU）
# 或：bash src/run_all_closed_loop.sh  # v2 反应式闭环避障（600 帧）
```

也可按如下双终端命令手动启动：

```bash
source src/ros2_env.sh

# 终端 1 — 进程 A：Isaac Sim 无头物理仿真 + LiDAR + HUD 渲染
CUDA_VISIBLE_DEVICES=0 "$ISAACLAB_PYTHON" src/ros_nav_sim.py --out ./out --frames 900 --fps 30

# 终端 2 — 进程 B：独立外部 ROS2 建图 + A* + Pure Pursuit 节点
"$ISAACLAB_PYTHON" src/nav_planner_node.py ./out

# 可选 — 将 PNG 序列编码为 30 fps MP4
ffmpeg -y -framerate 30 -i out/frames_main/%06d.png \
  -c:v libx264 -preset medium -pix_fmt yuv420p -b:v 6M \
  out/sweeper_ros2_nav_v3_30fps.mp4
```

如需复现反应式闭环避障（v2），将上述脚本替换为 `src/ros_sweeper_sim.py`（`--frames 600`）与 `src/ros_avoid_controller.py` 即可。

---

## 常见坑位与 Troubleshooting

1. **内置 ROS2 动态库 `dlopen` 失败（报 `liblibrosidl_runtime_c.so` 缺失）：** Kit 进程对裸库名忽略 `LD_LIBRARY_PATH`，且 `isaacsim.ros2.bridge` 回退逻辑拼接 `.../humble/lib` 与 `librosidl_runtime_c.so` 时漏了斜杠。*解决：* 在 `SimulationApp()` 之后、启用 `isaacsim.ros2.bridge` 之前调用 `preload_bundled_ros2("humble")` 以 `RTLD_GLOBAL` 预加载（见 `src/ros2_preload.py`）。
2. **离屏渲染仅约 0.1× 实时，机器人空地误判卡死倒车：** 墙钟超时在机器人刚起步时即触发。*解决：* 全部消息头写入 `帧号 / fps` 仿真时间戳，控制与脱困超时一律基于仿真时间计算。
3. **PhysX 速度驱动达不到指令速度（注释约 49%，比值约 52%）：** 先核查轮地接触与里程一致性（无打滑），再通过 `W_GAIN = 2.05` 标定补偿驱动阻尼差。
4. **机器人静止不动或里程计恒为 0：** 必须创建 `UsdPhysics.Scene`（否则 PhysX 不会步进）；获取实时位姿时每帧新建 `UsdGeom.XformCache`，切勿跨帧复用旧缓存。
5. **PhysX `raycast_closest` 返回全空：** 当前 stage 上改用 `laser_scan_analytic()` 解析式 2D 射线求交，对墙体与家具 AABB 输出标准 `LaserScan`。
6. **HUD 到点距离滞后严重：** `/nav_status` 若与 25 KB `/map` 共用队列易积压。*解决：* `/nav_status` 逐帧发布且队列深度设为 `1`，并始终展示真实欧氏距离。
7. **`psutil` 破坏扩展管理器进程探测：** 在 Isaac Lab Python 3.12 环境内锁定 `psutil==5.9.8`（无需 `sudo`）。
8. **无头 Linux 缺少 `DejaVuSans-Bold.ttf` 报错：** 仿真 HUD 硬编码了 `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`，缺少时可安装 `fonts-dejavu-core`（字体回退改造见 `CODE_REVIEW.md` `P1-17`）。
9. **双进程 DDS 发现失败：** 确认两终端 `ROS_DOMAIN_ID`、`RMW_IMPLEMENTATION=rmw_fastrtps_cpp` 完全一致，且 `ISAACSIM_ROS2_CORE` 指向内置 `isaacsim.ros2.core` 目录。

---

## Roadmap

与 [`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md) 的分批改进计划对齐：

- [x] **第一批 — 开箱可用与崩溃防护（除 `try/finally` 清理外已完成）：** 修正 `src/run_all_*.sh` 路径并新增 `src/ros2_env.sh.example`（`P0-01`）；修复 `ros_avoid_controller.py` 的 `deque(maxlen=256)`、`reversed(hist)` 与 `30 s` 脱困墙钟上限（`P0-02`）；为 `/cmd_vel` 增加 `isfinite` 与限幅保护（`P0-05`）；补充首帧 `/odom` 180 s 超时提醒（`P0-06`）。
- [x] **第二批（a）— 控制与逃脱保护（已完成）：** 仿真端有界排干 `spin_once` 就绪回调（`P0-03`）；起点/目标致死膨胀区逃脱回退（`P0-07`）；`pure_pursuit` 在 `|α| > 1.2 rad` 时原地转向（`P0-08`）。
- [ ] **第二批（b）— 建图与规划质量提升：** 统一占据阈值；实现标准整数 Bresenham 与欧氏距离膨胀；A\* 禁止斜向穿角；改进为 `plan_pts[idx:idx+12]` 前方障碍检测。
- [ ] **第三批 — 架构与 ROS2 标准化：** 补充 `try/finally` 退出清理与 `if __name__ == "__main__":`；抽离 `sim_common.py` 与 YAML 参数配置；`/map` 切换为 `TRANSIENT_LOCAL` QoS 并发布 `map -> odom` 静态 TF。

---

## License 与致谢

- 本项目采用 [MIT License](LICENSE) 开源协议（`Copyright (c) 2026 isaac-sweeper-ros2 contributors`）。
- 感谢 NVIDIA Isaac Sim 6.2、Isaac Lab、PhysX、FastDDS 与 ROS2 Humble（`isaacsim.ros2.core`）生态提供底层支撑。
- 视觉感知演示动图（`assets/demo_vision_perception.gif`）仅供展示参考，其模型权重与训练代码不在本仓库分发范围内。
