# DWA 局部规划控制器、膨胀层与路径平滑使用手册

> 本文档面向 `isaac-sweeper-ros2` 纯 Python 零重依赖导航增强模块：DWA（Dynamic Window Approach，动态窗口法）局部规划器（`src/dwa_local_planner.py`，含标准指数衰减膨胀层 `Inflation Layer`）、路径平滑器（`src/path_smoother.py`）、离线对比基准脚本（`src/benchmark_planners.py`）与离线交互式回放器（`docs/dwa_benchmark_viewer.html`）。

---

## 1. 模块定位与设计原则

在原有 v3.2 导航链路中，全局路径由手写 `A*` 生成，局部跟踪由 `Pure Pursuit` 完成。`Pure Pursuit` 计算极快（单拍约 `0.01 ms`），但它本质上只“盯着前瞻点追线”，**不感知当前帧局部动态障碍物**；同时 `A*` 输出的网格折线常带 `90°` 尖角，不利于差速轮平稳过弯。

新增的纯 Python 算法栈补齐了“**膨胀层代价场 + 平滑参考路径 + DWA 动态避障与动力学约束**”三层能力，并坚持三个原则：

- **零外部重依赖**：`src/dwa_local_planner.py` 与 `src/path_smoother.py` 仅使用 Python 标准库（`math`、`dataclasses`、`time`、`typing`），离线和 ROS2 节点内都能即插即用。
- **接口与语义严格对齐**：`Costmap2D` 与 `nav_planner_node.py` 坐标一致（`RES=0.05`、`OX=OY=-4.0`、`W=H=160`）；膨胀层参数（`robot_radius`、`inflation_radius`、`cost_scaling_factor`）与分段指数衰减公式严格对齐 Nav2 概念。
- **不侵入生产脚本**：原有 `src/ros_nav_sim.py` 与 `src/nav_planner_node.py` 行为保持 100% 不变，随时可按需切换对比。

---

## 2. 架构原理图

### 2.1 全链路数据流（膨胀层 → 路径平滑 → DWA）

```mermaid
flowchart LR
    M["原始占据栅格 / 静态障碍"] --> INF["Inflation Layer 指数衰减膨胀层"]
    INF --> SM["Path Smoother（重采样 + 梯度下降/三次样条）"]
    SM --> CHK{"高密度防碰撞校验"}
    CHK -->|"安全通过"| DWA["DWALocalPlanner 局部规划"]
    CHK -->|"越界风险"| FB["二分衰减或 100% 原样回退"]
    FB --> DWA
    INF --> DWA
    A["实时位姿 pose / 速度 vel / 障碍 obstacles"] --> DWA
    DWA --> B["动态窗口 Vd → Rollout 采样 → 制动安全过滤"]
    B -->|"无可行轨迹"| Z["安全急停兜底 (0.0, 0.0)"]
    B --> C["前向圆弧探测 + 三项代价评分 → 输出 (v, w)"]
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

### 3.1 代价地图膨胀层（Inflation Layer）通俗拆解

可以把膨胀层想象成“**沿着每面墙往外刷一层渐变警戒圈**”：越靠近墙，警告越红（代价越高），离得够远就恢复绿灯（`0.0`）。在 `Costmap2D.apply_inflation()` 中，以欧氏距离 $d$（单位 `m`）严格对齐 Nav2 的分段定义（以默认 `lethal_cost=100`、`inscribed_cost=99` 为例）：

- **致死占据区（$d = 0$）**：代价为 `lethal_cost`（`100.0`），障碍本体；
- **内切圆碰撞区（$0 < d \le r_{\text{robot}}$）**：代价为 `inscribed_cost`（`99.0`），机器人中心一旦踩进来身体必然刮蹭；
- **指数衰减警戒带（$r_{\text{robot}} < d \le r_{\text{inflation}}$）**：

$$\text{cost}(d) = c_{\text{inscribed}} \cdot \exp\bigl(-k \cdot (d - r_{\text{robot}})\bigr)$$

其中 $k$ 是 `cost_scaling_factor`（衰减越快警戒带越陡峭），计算结果会钳位到严格小于 `inscribed_cost`，避免浮点误差把外圈误判成内切碰撞区；
- **自由通行区（$d > r_{\text{inflation}}$）**：保持 `0.0`；未知格（原始值 `< 0`）默认不覆盖（可通过 `inflate_unknown=True` 开启）。

### 3.2 路径平滑器（Path Smoother）通俗拆解

可以把平滑器想象成“**在折线拐角绑一根弹性橡皮筋，拉直尖角的同时有墙壁斥力挡着别往墙上拽**”：

1. **输入清洗与均匀重采样**：自动过滤 `NaN`/`Inf`/空值与连续重合点，锁定精确起终点。
2. **三种平滑模式**：
   - `gradient`（梯度下降）：同时平衡四股力——**数据保真**（别偏离原路太远）、**二阶差分平滑**（拉直折角）、**曲率超限惩罚**（专治尖锐急弯）、**障碍与膨胀梯度排斥**（沿代价下降方向推离高代价区）；
   - `cubic_spline`（自然三次样条）：使用纯 Python Thomas 追赶法按弧长参数化拟合光滑曲线并均匀重采样；
   - `hybrid`（默认）：先做梯度下降避障拉顺，再用自然三次样条精修弧长曲率。
3. **防碰撞安全底线（绝不把安全路径拉进墙里）**：  
   平滑后的每一段都会按 ≤ 半个栅格分辨率的步长做高密度采样校验（绝不踩入致死格、内切膨胀区 `>= max_allowed_cost` 或小于 `robot_radius + safety_margin`）。若候选路径存在越界：
   - `hybrid` 模式优先退回无过冲的梯度下降结果；
   - 否则按 `0.5、0.25、...` 二分衰减平滑力度向原始安全路径靠拢；
   - 极端死胡同或原始路径本身已穿墙时，**100% 原样返回原始路径**并标记 `fallback_used=True`。

---

## 4. 快速上手与无缝接入示例

### 4.1 独立调用（纯 Python 离线场景）

```python
from dwa_local_planner import Costmap2D, DWAConfig, DWALocalPlanner, InflationConfig
from path_smoother import PathSmootherConfig, build_inflated_costmap, smooth_path

obstacles = [(1.2, 0.0, 0.25)]  # 支持 (x,y)、(x,y,r)、(x0,x1,y0,y1) 或 Costmap2D
raw_path = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.5, 1.0)]

# 1) 构建指数衰减膨胀层
inf_cfg = InflationConfig(robot_radius=0.17, inflation_radius=0.55, cost_scaling_factor=5.0)
cm = build_inflated_costmap(obstacles, inflation=inf_cfg)

# 2) 平滑参考路径（自动执行高密度防碰撞回退校验）
sm_res = smooth_path(raw_path, costmap=cm, obstacles=obstacles, config=PathSmootherConfig(mode="hybrid"))
safe_path = sm_res.path

# 3) DWA 局部跟踪与动态避障
planner = DWALocalPlanner(DWAConfig(v_max=0.70, w_max=1.10, robot_radius=0.17, safety_margin=0.06))
v, w = planner.compute_cmd((0.0, 0.0, 0.0), (0.20, 0.0), safe_path, obstacles, costmap=cm)
print(v, w, sm_res.status, sm_res.after_metrics.max_curvature, planner.last_status)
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

> 注意：`DWALocalPlanner`、`InflationConfig` 与 `PathSmoother` 都会在初始化/执行时自动校验所有配置参数（拒绝 `NaN`/`Inf`、负半径、权重全零、`inflation_radius < robot_radius`、`v_min > v_max` 等异常配置并抛出中文 `ValueError`）。

### 5.1 膨胀层与路径平滑器关键参数（`InflationConfig` / `PathSmootherConfig`）

| 参数 | 默认值 | 物理意义 | 调大影响 | 调小影响 |
|---|---:|---|---|---|
| `robot_radius` | `0.17` m | 内切圆碰撞半径 | 内切禁行圈更宽 | 允许更贴近障碍边缘 |
| `inflation_radius` | `0.55` m | 指数衰减最大影响半径 | 提前更远绕开墙壁 | 警戒带收窄，更贴墙走 |
| `cost_scaling_factor` | `5.0` 1/m | 指数衰减速率 | 代价随距离掉得更快 | 软代价更缓、路径更居中 |
| `mode` | `"hybrid"` | 平滑策略 | — | 可选 `gradient` / `cubic_spline` |
| `weight_data` / `weight_smooth` | `0.28` / `0.50` | 保真 vs 拉直权重 | 更贴原路 / 弯角更圆 | 更容易偏离原路 / 保留折角 |
| `weight_obstacle` | `0.30` | 障碍与膨胀梯度排斥权重 | 更主动远离高代价区 | 更贴近膨胀边缘切弯 |
| `weight_curvature` / `max_curvature` | `0.14` / `1.60` | 曲率软上限约束 | 尖角拉得更平 / 允许更急弯 | 约束减弱 / 要求更大转弯半径 |
| `max_allowed_cost` | `98.5` | 防碰撞校验禁行代价上限 | 严禁踏入内切区 (`99`) 与致死区 (`100`) | 拒绝更高软代价区域、更易回退 |
| `collision_check_step` | `0.025` m | 逐段高密度校验采样步长 | 校验更快 | 校验更细（且不大于半格分辨率） |

---

## 6. 离线基准与交互式回放器

### 6.1 常用命令

```bash
# 运行全量离线单元测试（含 DWA、膨胀层、路径平滑与 HTML 结构校验）
pytest -v tests/

# 终端打印 Pure Pursuit vs 原始折线 DWA vs 膨胀层平滑路径 DWA 对比表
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
| `M` | 切换叠加视图 / 并排对比视图（原始 DWA vs 平滑 DWA） |
| `T` | 显示 / 隐藏历史轨迹线 |
| `A` | 显示 / 隐藏机器人安全裕度圈 |
| `L` | 显示 / 隐藏 DWA 当前预测圆弧 |
| `S` | 显示 / 隐藏膨胀层平滑参考路径 |
| `I` | 显示 / 隐藏静态膨胀代价热力图 |
| `D` | 切换深色 / 浅色高对比度主题 |
| `?` / `H` / `Esc` | 打开或关闭快捷键说明弹窗 |

### 6.3 基准实测结论（6 场景统一动力学）

#### 汇总对比表

| 方案 | 到达率 | 无碰撞到达率 | 均值路径长(m) | 参考最大曲率(均值/最差, 1/m) | 最小安全裕度(最差/均值, m) | 平滑耗时(ms) | 单拍耗时(ms) | 角速度平滑度(rad/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Pursuit | 100.0% (6/6) | 33.3% (2/6) | 3.727 | 1.939 / 5.834 | -0.410 / -0.099 | 0.00 | 0.012 | 0.135 |
| DWA（原始折线） | 66.7% (4/6) | 66.7% (4/6) | 3.727 | 1.939 / 5.834 | -0.187 / +0.027 | 0.00 | 11.808 | 0.330 |
| Smoothed + DWA（膨胀层平滑） | 66.7% (4/6) | 66.7% (4/6) | 3.612 | 1.013 / 3.196 | -0.176 / +0.053 | 37.85 | 14.553 | 0.353 |

#### 关键改进（原始折线 + DWA vs 膨胀层平滑路径 + DWA）

- **参考路径更短更顺**：均值总长由 `3.727 m` 降至 **`3.612 m`**（`static_furniture` 从 `5.363` 缩至 `4.923 m`，`turn_with_dynamic` 从 `3.900` 缩至 `3.651 m`）。
- **急弯曲率大幅下降**：均值/最差最大曲率由 `1.939 / 5.834` 降至 **`1.013 / 3.196` 1/m**（分别下降 **47.8% / 45.2%**）。
- **安全裕度显著提升**：全局均值最小安全裕度由 `+0.027 m` 提升至 **`+0.053 m`**（接近翻倍），最差碰撞深度由 `-0.187 m` 收敛至 `-0.176 m`（`static_furniture` `+0.295 → +0.340 m`，`dynamic_crossing` `+0.110 → +0.191 m`）。
- **实时性充足**：一次性平滑耗时均值 `37.85 ms`（直线场景 `2.9~5.0 ms`，家具双拐角场景 `165.59 ms`）；叠加 `Costmap2D` 软代价查询后单拍 DWA 耗时 `14.553 ms`，仍远低于 `10 Hz` 控制周期 `100 ms` 预算。
- **零碰撞场景覆盖**：静态家具、突发静态圆障、动态横向穿越、蛇形窄道全部实现零碰撞到达；未到达的两个场景均为“无速度预测的极端迎面/拐角往返动态障碍”。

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

### Q6：为什么 `PathSmoother` 返回了 `FALLBACK_PARTIAL` 或 `FALLBACK_ORIGINAL`？
- 这表示平滑器的**防碰撞安全底线生效了**：
  1. `FALLBACK_PARTIAL`：三次样条在急弯处出现轻微过冲触碰膨胀区，已自动退回无过冲的梯度下降结果或二分衰减路径；
  2. `FALLBACK_ORIGINAL`：要么原始路径本身已经穿墙/侵入内切圆（如死胡同），要么极窄走廊内连微小偏移都会擦墙，系统选择 100% 原样保留原始路径，绝不制造假安全。
- 可查看 `res.message`、`res.before_metrics` 与 `res.after_metrics` 快速定位原因。

### Q7：如何确认离线修改没有引入异常或敏感信息？
- 运行 `python -m py_compile src/*.py tests/*.py` 与 `pytest -v tests/`；
- 如修改了 `src/benchmark_viewer.py`，重新导出 `docs/dwa_benchmark_viewer.html` 后检查无外部 `http://`/`https://` 链接并用 `node --check` 校验内联脚本语法。
