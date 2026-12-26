# DWA 局部规划控制器使用手册与原理指南

> 本文档面向 `isaac-sweeper-ros2` 新增的纯 Python 零重依赖 DWA（Dynamic Window Approach，动态窗口法）局部规划模块（`src/dwa_local_planner.py`）、离线对比基准脚本（`src/benchmark_planners.py`）与离线交互式回放器（`docs/dwa_benchmark_viewer.html`）。

---

## 1. 模块定位与设计原则

在原有 v3.2 导航链路中，全局路径由手写 `A*` 生成，局部跟踪由 `Pure Pursuit` 完成。`Pure Pursuit` 计算极快（单拍约 `0.01 ms`），但它本质上只“盯着前瞻点追线”，**不感知当前帧局部动态障碍物**。

新增的 `DWALocalPlanner` 补齐了“局部动态避障 + 动力学可行性约束”这一层能力，并坚持三个原则：

- **零外部重依赖**：仅依赖 Python 标准库 `math`、`dataclasses`、`typing`，离线和 ROS2 节点内都能即插即用。
- **接口完全对齐**：与 `nav_planner_node.py` 的 2D 占据栅格和膨胀代价图坐标语义一致（`RES=0.05`、`OX=OY=-4.0`、`W=H=160`、`R_LETHAL=3`、`R_SOFT=7`），并提供统一的 `compute_cmd(pose, vel, path, obstacles)` 调用签名。
- **不侵入生产脚本**：原有 `src/ros_nav_sim.py` 与 `src/nav_planner_node.py` 行为保持 100% 不变，随时可按需切换对比。

---

## 2. 架构原理图

### 2.1 单周期控制数据流

```mermaid
flowchart LR
    A["输入：位姿 pose / 速度 vel / 参考路径 path / 障碍 obstacles"] --> B["输入校验与异常清洗（NaN / Inf / 畸形类型）"]
    B -->|"异常或空路径"| Z["安全急停兜底 (0.0, 0.0)"]
    B --> C["到达目标容差检查"]
    C -->|"dist_goal <= goal_tolerance"| Z2["停靠 GOAL_REACHED (0.0, 0.0)"]
    C --> D["计算动态窗口 Vd（速度上限 ∩ 加减速能力）"]
    D --> E["前向轨迹 Rollout 采样（差速轮圆弧积分）"]
    E --> F["碰撞与制动距离安全性过滤（几何障碍 + Costmap2D）"]
    F -->|"无可行轨迹"| Z
    F --> G["前向圆弧无障探测 dist(v, w) + 三项代价评分"]
    G --> H["选取总代价最小指令并钳位输出 (v, w)"]
```

### 2.2 与现有 ROS2 导航节点的协作时序

```mermaid
sequenceDiagram
    participant Sim as "仿真 / 底盘 (/scan, /odom)"
    participant Map as "占据栅格与膨胀代价图"
    participant AStar as "全局规划 A*"
    participant DWA as "DWALocalPlanner"

    Sim->>Map: "更新激光雷达与里程计"
    Map->>AStar: "输出 dist / occ 代价场"
    AStar->>DWA: "下发全局参考路点 path"
    Map->>DWA: "提供 Costmap2D 或局部障碍列表"
    Sim->>DWA: "提供当前位姿 pose 与速度 vel"
    DWA-->>Sim: "发布限幅后速度指令 /cmd_vel (v, w)"
```

---

## 3. 核心原理通俗拆解

可以用“开车过拥挤小巷”来理解 DWA 的每一步：

1. **动态窗口（油门和方向盘这一拍最多能调多大）**  
   机器人不是理想质点，不能一瞬间从 `0` 跳到 `0.7 m/s`。控制器同时取两条限制的交集：
   - 硬件物理极值：`[v_min, v_max] × [-w_max, w_max]`；
   - 单拍加减速可达范围：`[v - a_decel·dt, v + a_accel·dt] × [w - a_w·dt, w + a_w·dt]`。
2. **前向 Rollout 采样（先在脑海里试开 1.5 秒）**  
   在动态窗口里均匀采出 `v_samples × w_samples` 组候选速度（默认 `9 × 17` 档，并显式补入 `w = 0` 和 `v = 0` 方便直行和驻停），用差速轮圆弧运动学公式各往前模拟 `1.5 s`。
3. **碰撞与制动距离过滤（淘汰必撞和刹不住的方案）**  
   对每条轨迹逐点检查：
   - 距点/圆/AABB 盒障碍的表面净距是否大于 `safety_margin`；
   - 所在 `Costmap2D` 栅格是否达到致死阈值；
   - 按当前车速急刹所需距离 `v² / (2 · max_decel_v)` 往前再多探一段，避免贴着预测尽头刹不住车。
4. **三项标准评价代价（越小越优）**  
   - **朝向/路径对齐代价（`heading_cost`）**：综合轨迹末态车头朝向前瞻点的偏角与剩余距离；
   - **障碍物距离代价（`clearance_cost`）**：同时结合侧向最小净距、膨胀代价图软代价带，以及经典 `dist(v, w)` 前向圆弧可通行弧长（消除障碍正对车头时直行停死的局部极小值）；
   - **速度收益代价（`velocity_cost`）**：远距巡航鼓励靠近 `v_max`，进入目标减速区或目标在正后方时自动压低参考速度 `v_ref`，引导平稳减速停靠或原地转向。
5. **安全急停兜底**  
   当输入含 `NaN`/`Inf`、路径为空、或死胡同里所有候选轨迹都不可行时，立即返回 `(0.0, 0.0)` 并记录 `last_status`（如 `EMERGENCY_STOP`、`INVALID_INPUT`、`EMPTY_PATH`、`GOAL_REACHED`）。

---

## 4. 快速上手与无缝接入示例

### 4.1 独立调用（纯 Python 离线场景）

```python
from dwa_local_planner import Costmap2D, DWAConfig, DWALocalPlanner

cfg = DWAConfig(v_max=0.70, w_max=1.10, robot_radius=0.17, safety_margin=0.06)
planner = DWALocalPlanner(cfg)

pose = (0.0, 0.0, 0.0)          # (x, y, yaw)
vel = (0.20, 0.0)               # (当前线速度, 当前角速度)
path = [(0.0, 0.0), (1.0, 0.0), (2.5, 0.0)]
obstacles = [(1.2, 0.0, 0.25)]  # 支持 (x,y)、(x,y,r)、(x0,x1,y0,y1) 或 Costmap2D

v, w = planner.compute_cmd(pose, vel, path, obstacles)
print(v, w, planner.last_status, planner.last_min_clearance)
```

### 4.2 对接现有 2D 膨胀代价图（无痛替换 `pure_pursuit`）

在后续需要切换到 DWA 的分支或节点中，只需将 `nav_planner_node.py` 的 `build_costmap()` 产出的 `cost` 数组包成 `Costmap2D`：

```python
cm = Costmap2D(cost, origin_x=OX, origin_y=OY, resolution=RES, lethal_cost=100.0)
v, w = planner.compute_cmd(
    pose=(x, y, yaw),
    vel=(cur_v, cur_w),
    path=plan_pts,
    obstacles=cm,            # 也可同时传几何障碍 obstacles=obs 和 costmap=cm
    dist_goal=dist_goal,
)
```

---

## 5. 参数调优速查表（`DWAConfig`）

| 参数 | 默认值 | 物理意义 | 调大影响 | 调小影响 |
|---|---:|---|---|---|
| `v_max` | `0.70` m/s | 最大前进线速度 | 通行更快，但制动距离变长 | 更保守、更易过窄弯 |
| `v_min` | `0.0` m/s | 最小线速度（负值允许倒车） | 仅允许向前/原地转 | 设为 `-0.2` 可支持倒车脱困 |
| `w_max` | `1.10` rad/s | 最大角速度幅值 | 转向更快 | 航向更稳但急弯半径更大 |
| `max_accel_v` / `max_decel_v` | `1.00` / `1.50` | 线加/减速度上限 | 提速或刹停更敏捷 | 动作更柔和但避障响应变慢 |
| `max_accel_w` | `2.20` rad/s² | 角加速度上限 | 突然遇障时更快打舵 | 转向更顺滑、角速度抖动更小 |
| `dt` / `predict_time` | `0.10` / `1.50` s | 控制周期与前向预测视野 | 提前更远绕障，但耗时微增 | 反应偏短视 |
| `v_samples` / `w_samples` | `9` / `17` | 动态窗口采样档位数 | 轨迹更精细，但 CPU 耗时上升 | 更快，但路径可能呈阶梯状 |
| `robot_radius` / `safety_margin` | `0.17` / `0.06` m | 等效车体半径与安全缓冲 | 避障更远离障碍，但窄道更易停住 | 更容易钻窄道，擦碰风险上升 |
| `heading_weight` | `0.44` | 朝向/路径对齐权重 | 更紧贴路径、回正更快 | 更容易为了躲障碍大幅偏航 |
| `clearance_weight` | `0.36` | 障碍物距离权重 | 更倾向走宽敞中线 | 更敢贴障走捷径 |
| `velocity_weight` | `0.20` | 速度收益权重 | 更积极保持高速 | 遇障时更倾向减速观察 |
| `free_space_horizon` | `2.20` m | 前向圆弧无障探测上限 | 更早对正前方障碍启动转向 | 靠近障碍才开始偏转 |
| `slow_down_dist` / `goal_tolerance` | `0.85` / `0.28` m | 减速区阈值与停靠容差 | 进站减速更早、停靠更稳 | 更晚刹车，容易过冲 |

> 注意：`DWALocalPlanner` 在初始化时会自动校验所有配置参数（拒绝 `NaN`/`Inf`、负半径、权重全零、`v_min > v_max` 等异常配置并抛出中文 `ValueError`）。

---

## 6. 离线基准与交互式回放器

### 6.1 常用命令

```bash
# 运行全量离线单元测试（原 54 条 + DWA 新增用例）
pytest -v tests/

# 终端打印 Pure Pursuit vs DWA 对比表
python src/benchmark_planners.py

# 重新导出零依赖离线交互式 HTML 回放器
python src/benchmark_planners.py --html docs/dwa_benchmark_viewer.html
```

### 6.2 交互式回放器快捷键

直接用任意现代浏览器打开 [dwa_benchmark_viewer.html](dwa_benchmark_viewer.html)（离线单文件、零外部 CDN、支持深浅主题与窄屏手机浏览）：

| 按键 | 功能 |
|---|---|
| `Space` | 播放 / 暂停回放 |
| `←` / `→` | 单步后退 / 前进一帧（按住 `Shift` 快进 10 帧） |
| `R` | 重置到第 0 帧 |
| `1` – `6` | 快速切换 6 个测试场景 |
| `M` | 切换叠加视图 / 并排对比视图 |
| `T` | 显示 / 隐藏历史轨迹线 |
| `A` | 显示 / 隐藏机器人安全裕度圈 |
| `L` | 显示 / 隐藏 DWA 当前预测圆弧 |
| `D` | 切换深色 / 浅色高对比度主题 |
| `?` / `H` / `Esc` | 打开或关闭快捷键说明弹窗 |

### 6.3 基准实测结论（6 场景统一动力学）

- **Pure Pursuit**：到达率 `100.0% (6/6)`，无碰撞到达率 `33.3% (2/6)`，碰撞 `4/6`，最小净距最差/均值 `-0.410 / -0.099 m`，平均耗时约 `0.01 ms`。
- **DWA**：到达率 `66.7% (4/6)`，无碰撞到达率 `66.7% (4/6)`（翻倍），碰撞 `2/6`，最小净距最差/均值 `-0.187 / +0.027 m`，平均耗时约 `11.8 ms`（远低于 `10 Hz` 控制周期 `100 ms`）。
- 静态家具、突发静态圆障、动态横向穿越、蛇形窄道全部实现 **零碰撞到达**；未到达的两个场景均为“无速度预测的极端迎面/拐角往返动态障碍”，详见下方排查说明。

---

## 7. 常见问题排查（FAQ）

### Q1：遇到正前方障碍物直接停死，不向左也不向右绕？
- 检查 `free_space_horizon` 是否过小，或 `heading_weight` 是否远高于 `clearance_weight`；
- 检查 `max_accel_w` 与 `dt` 是否过小导致单拍角速度几乎为 `0`。

### Q2：机器人总是在空地原地打转或左右来回晃？
- 若目标位于车体后方（`|航向差| > 81°`），控制器会主动压低线速度先原地掉头，属于正常行为；
- 若直行贴障时左右振荡，可适度降低 `w_max` / `max_accel_w`，或略微提高 `clearance_weight` 让轨迹稳定偏向宽敞一侧。

### Q3：为什么频繁返回 `EMERGENCY_STOP`（`v=0, w=0`）？
- 常见原因有三种：
  1. 机器人当前距离障碍物已小于 `robot_radius + safety_margin`（侵入安全裕度圈）；
  2. 高速进入死胡同或急弯，单拍最大减速度下 `v_lo` 仍偏高，导致动态窗口内所有轨迹都在预测期内碰撞或刹不住；
  3. 传入了 `Costmap2D` 且机器人位置越界（越界查询默认返回致死代价 `100.0`）。
- 排查时打印 `planner.last_status`、`planner.last_window`、`planner.last_feasible_count` 与 `planner.last_min_clearance` 即可快速定位。

### Q4：动态障碍迎面冲来时驻停仍被擦碰怎么办？
- 当前 `DWALocalPlanner` 仅消费当前帧快照，不包含障碍物速度估计。生产环境中建议叠加：
  1. 简单的障碍物中心差分速度预测（常速外推 `0.5~1.0 s`）；
  2. 为 `DWAConfig` 开放适度倒车（如 `v_min=-0.20`）以支持窄道礼让退避；
  3. 与上层 `A*` 重规划配合，在停滞超时后触发局部脱困。

### Q5：单拍 CPU 耗时偏高怎么优化？
- 可适当降低 `v_samples` / `w_samples`（如 `7 × 13`），或增大 `sim_dt`（如 `0.15 s`）；
- 传入 `Costmap2D` 或只传入局部雷达视距内（例如 `2.5 m` 内）的障碍物，避免每拍遍历全图远端障碍。

### Q6：如何确认离线修改没有引入异常或敏感信息？
- 运行 `python -m py_compile src/*.py tests/*.py` 与 `pytest -v tests/`；
- 如修改了 `src/benchmark_viewer.py`，重新导出 `docs/dwa_benchmark_viewer.html` 后检查无外部 `http://`/`https://` 链接并用 `node --check` 校验内联脚本语法。
