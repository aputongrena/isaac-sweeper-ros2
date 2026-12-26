# 全仓深度 Code Review 报告（`isaac-sweeper-ros2`）

> 审查日期：2026-12-26  
> 审查范围：全仓 9 个源码/脚本文件、2 份历史验收报告、1 份原有 README 及仓库配置（`.gitignore` / `.gitattributes` / `LICENSE`）  
> 变更边界：本报告中所有 **P0 / P1 级核心控制、通信与仿真流程问题**均仅给出诊断与建议修复代码片段，**未改动生产逻辑**，待确认后再执行；低风险 **P2 级规范优化及显而易见的边界越界防护**已同步落地，见文末说明。

---

## 1. 审查范围与总览

| 文件路径 | 行数 | 角色说明 |
|---|---:|---|
| `src/nav_planner_node.py` | 389 | 导航版进程 B：在线占据栅格建图、膨胀代价层、8 邻域 A*、Pure Pursuit |
| `src/ros_nav_sim.py` | 735 | 导航版进程 A：Isaac Sim 6.2 PhysX 差速底盘、解析式 2D LiDAR、固定云台 HUD 渲染 |
| `src/ros_avoid_controller.py` | 143 | 闭环避障版进程 B：扇区距离反应式避障、仿真时钟卡死检测与脱困 |
| `src/ros_sweeper_sim.py` | 660 | 闭环避障版进程 A：Isaac Sim 6.2 PhysX 差速底盘、跟随式机位 HUD 渲染 |
| `src/ros2_preload.py` | 43 | 内置 ROS2 Humble 动态库 `RTLD_GLOBAL` 预加载工具 |
| `src/report_gen_nav_v3.py` | 70 | 导航版验收报告自动生成脚本 |
| `src/report_gen_v2.py` | 66 | 闭环避障版验收报告自动生成脚本 |
| `src/run_all_nav_v3.sh` | 80 | 导航版一键后台编排与视频编码脚本 |
| `src/run_all_closed_loop.sh` | 79 | 闭环避障版一键后台编排与视频编码脚本 |
| `docs/nav_v3_report.md` | 63 | v3.2 实测验收报告 |
| `docs/ros2_closed_loop_report.md` | 47 | v2 实测验收报告 |

### 严重度统计

| 等级 | 含义 | 数量 | 状态 |
|---|---|---:|---|
| **P0** | 潜在崩溃、逻辑失效或开箱即失败 | 8 | 第一批 P0-01～P0-08 均已落地修复并补充回归测试 |
| **P1** | 健壮性、性能、ROS2/DDS 规范与边界隐患 | 18 | `P1-08`（`rmin` 噪声过滤）与单调时钟已顺手修复，其余待后续迭代 |
| **P2** | 代码规范、死代码、硬编码与可维护性 | 11 | 安全项已落地（未用导入/死变量清理、Docstring/类型注解、UTF-8 文件编码、报告句柄关闭） |

---

## 2. Top 5 优先处理发现

1. **[P0-01] `src/run_all_*.sh` 脚本路径与当前仓库目录失配且缺少 `ros2_env.sh`**：直接按 README 执行 `bash src/run_all_nav_v3.sh` 会因找不到 `$DIR/ros_nav_sim.py`、`report_gen.py` 及 `ros2_env.sh` 而立即失败。
2. **[P0-02] `src/ros_avoid_controller.py` 卡死历史队列 `maxlen=64` 小于 3.0 s 仿真帧数（90 帧）**：在 30 Hz 仿真时间正常接收 `/odom` 时，队列最多只存 `2.13 s` 历史，导致“连续 3.0 s 位移 < 0.10 m”条件几乎永不触发；且即便触发，墙钟上限 `8.0 s` 也会在约 `0.87 s` 仿真时间处提前截断 `1.2 s` 脱困动作。
3. **[P0-03] `src/ros_nav_sim.py` 单帧仅调用一次 `rclpy.spin_once(..., timeout_sec=0.0)` 导致 `/cmd_vel` 饿死**：实测数据已印证——v2（1 个订阅）600 帧收到 300 条 `/cmd_vel`（50%），而 v3（5 个订阅）900 帧仅收到 169 条（18.8%），高频 `/nav_status`/`/map` 抢占了单次回调机会。
4. **[P0-04] `src/nav_planner_node.py` 坐标转换与越界空指针隐患**：`int()` 向零截断会把地图西/南边界外（如 `x = -4.02`）误映射进栅格索引 `0`；`integrate_scan()` 与目标回退循环未对 `w2c()` 返回的 `None` 判空（**本轮已落地最小安全防护，见第 6 节**）。
5. **[P0-05] `src/ros_nav_sim.py` / `src/ros_sweeper_sim.py` `/cmd_vel` 缺少有限值（`NaN`/`Inf`）校验与速度限幅**：异常控制消息会直接透传至 PhysX `DriveAPI.TargetVelocityAttr`，可能导致物理引擎发散或刚体飞出。

---

## 3. P0 级详细发现（潜在崩溃 / 核心逻辑缺陷 / 开箱阻断）

### P0-01：`run_all_*.sh` 启动路径与仓库目录结构不匹配，且依赖未入库的 `ros2_env.sh`
- **位置**：
  - `src/run_all_nav_v3.sh`（第 4、17、34、49、76 行）
  - `src/run_all_closed_loop.sh`（第 4、16、33、48、75 行）
- **触发条件**：在仓库根目录执行 `bash src/run_all_nav_v3.sh` 或 `bash src/run_all_closed_loop.sh`。
- **问题分析**：
  - `DIR` 解析为仓库根目录，但脚本却引用 `$DIR/ros_nav_sim.py`、`$DIR/nav_planner_node.py`、`$DIR/report_gen.py`（真实路径分别为 `$DIR/src/ros_nav_sim.py`、`$DIR/src/nav_planner_node.py`、`$DIR/src/report_gen_nav_v3.py`；闭环脚本同理指向 `$DIR/src/ros_sweeper_sim.py`、`$DIR/src/ros_avoid_controller.py`、`$DIR/src/report_gen_v2.py`）。
  - `source "$PROBE/ros2_env.sh"` 引用了未提交到仓库的本地环境脚本（`.gitignore` 仅忽略 `ros2_env.local.sh`），未做存在性判断。
- **修复建议**：修正相对路径至 `$DIR/src/...`，为 `ros2_env.sh` 提供 `[ -f ... ]` 保护并新增 `ros2_env.sh.example` 模板。

```bash
# 建议修改片段（以 src/run_all_nav_v3.sh 为例）
SRC_DIR="$DIR/src"
ENV_SCRIPT="$PROBE/ros2_env.sh"
if [ -f "$ENV_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SCRIPT"
elif [ -z "${ISAACSIM_ROS2_CORE:-}" ]; then
  echo "[stage] ERROR: ros2_env.sh not found and ISAACSIM_ROS2_CORE is unset" | tee -a "$RESULT"
  exit 1
fi
# 进程 A / B 与报告脚本均指向 $SRC_DIR：
# "$PY" "$SRC_DIR/ros_nav_sim.py" ...
# "$PY" "$SRC_DIR/nav_planner_node.py" ...
# "$PY" "$SRC_DIR/report_gen_nav_v3.py" "$OUT"
```

### P0-02：闭环避障控制器卡死检测窗口不足（`maxlen=64` vs 90 帧），且脱困查找方向相反
- **位置**：`src/ros_avoid_controller.py` 第 66、103–111 行
- **触发条件**：仿真端稳定以 30 Hz 仿真时间发布 `/odom`，且机器人被近距障碍物完全卡住。
- **问题分析**：
  - `hist = collections.deque(maxlen=64)` 按唯一 `sim_t` 采样，在 30 fps（1/30 s/帧）下最多保留 `64 / 30 = 2.13 s` 的历史，而第 105 行判断 `t <= sim_t - 3.0`，需要至少 90 帧跨度；只要 `/odom` 丢帧少于 26 帧，卡死判定**静默失效**。这与 `docs/ros2_closed_loop_report.md` 所述的“连续 3.0 s（90 帧）”不一致。
  - 第 104 行从队列头（最老样本）正向遍历 `break`，即便将来调大 `maxlen`，拿到的也是队列里最旧的一帧而非最接近 `sim_t - 3.0` 的那一帧。
  - 另见第 97 行：`now - recover_wall0 < 8.0` 在实测 `184.35 s / 20 s ≈ 9.2×` 慢速离屏下，会把 `1.2 s` 仿真时间脱困（约 `11.1 s` 墙钟）提前截断至约 `0.87 s`。
- **修复建议**：调大 `maxlen`（如 `256`）并改为 `reversed(hist)` 反向查找最近满足 `t <= sim_t - 3.0` 的记录，同时放宽或取消脱困墙钟硬截断。

```python
# 建议修改片段
hist = collections.deque(maxlen=256)  # 覆盖 30 Hz 下超过 8 s 的仿真历史
# ...
disp3 = None
for (t, hx, hy) in reversed(hist):
    if t <= sim_t - 3.0:
        disp3 = math.hypot(STATE["odom"][0] - hx, STATE["odom"][1] - hy)
        break
# 脱困以仿真时间为准，墙钟保护仅防止仿真进程僵死（例如 30.0 s）
in_recover = recover_until is not None and sim_t < recover_until and (now - recover_wall0 < 30.0)
```

### P0-03：仿真进程每帧仅调用一次 `spin_once`，造成多订阅场景 `/cmd_vel` 回调饥饿
- **位置**：`src/ros_nav_sim.py` 第 610 行；`src/ros_sweeper_sim.py` 第 532 行
- **触发条件**：进程 B 以高于进程 A 渲染帧率的频率发布多个话题（尤其是 `ros_nav_sim.py` 订阅了 `/cmd_vel`、`/map`、`/inflated`、`/plan`、`/nav_status` 共 5 个话题）。
- **实测佐证**：
  - `docs/ros2_closed_loop_report.md`（1 个订阅）：600 帧收到 `/cmd_vel` 300 条（50.0%）。
  - `docs/nav_v3_report.md`（5 个订阅）：900 帧仅收到 `/cmd_vel` 169 条（18.8%），B 侧发出 3639 条。单次 `spin_once(timeout_sec=0.0)` 每次只处理队列中 **1 条**就绪回调，导致控制指令和最新 `/nav_status` 被高频话题积压挤占。
- **修复建议**：每物理步循环排干当前就绪队列（设置上限防死循环，例如最多 64 次，或改用独立线程执行器配合锁保护共享状态）。

```python
# 建议修改片段（有界排干就绪回调）
for _ in range(64):
    # 若当前无更多就绪回调，rclpy.spin_once(timeout_sec=0.0) 会立即返回
    rclpy.spin_once(node, timeout_sec=0.0)
```

> 注：若需要严格消除无效空转，可检查 `executor` 事件或改用后台线程 `MultiThreadedExecutor` + `threading.Lock` 保护 `CMD` 与 `MAPS`。

### P0-04：`nav_planner_node.py` 栅格坐标截断错误与 `w2c()` 返回 `None` 未判空
- **位置**：`src/nav_planner_node.py` 第 76–81、93、101、105、312–318 行
- **触发条件**：机器人位姿或目标点落在地图 `[-4.0, 4.0)` 之外，例如 `x = -4.02` 或物理碰撞导致越界。
- **问题分析**：
  - `int((x - OX) / RES)` 对负数向零截断：当 `x = -4.02`、`OX = -4.0`、`RES = 0.05` 时，`int(-0.4) == 0`，把界外点错误映射到有效索引 `0`。
  - 第 93 行 `w2c(x, y)[0]` 与第 318 行 `goalc[0] + di` 在返回 `None` 时直接触发 `TypeError`。
- **当前状态**：已在保持正常界内行为完全一致的前提下，于本轮 P2 安全优化中落地最小防护（改用 `math.floor` 并补充 `None` 判空）。

### P0-05：`/cmd_vel` 订阅缺少 `NaN`/`Inf` 校验与速度限幅
- **位置**：`src/ros_nav_sim.py` 第 123–127、618–622 行；`src/ros_sweeper_sim.py` 第 87–91、540–544 行
- **触发条件**：外部调试节点、手动 `ros2 topic pub` 或异常控制器发出含 `NaN`/`Inf` 或超大线速度/角速度的 `Twist`。
- **影响**：非有限值或极端转速直接写入 `DriveAPI.TargetVelocityAttr`，会导致 PhysX 关节求解器发散、刚体飞出房间或里程计污染。
- **修复建议**：

```python
# 建议修改片段
MAX_CMD_V = 0.80   # m/s，结合任务需求设定
MAX_CMD_W = 1.50   # rad/s

def on_cmd(msg: Twist) -> None:
    v = float(msg.linear.x)
    w = float(msg.angular.z)
    if not (math.isfinite(v) and math.isfinite(w)):
        return
    CMD["v"] = max(-MAX_CMD_V, min(MAX_CMD_V, v))
    CMD["w"] = max(-MAX_CMD_W, min(MAX_CMD_W, w))
    CMD["stamp"] = time.monotonic()
    CNT["cmd_recv"] += 1
```

### P0-06：进程 B（导航与避障节点）在从未收到首帧 `/odom` 时会永久挂起
- **位置**：
  - `src/nav_planner_node.py` 第 271 行
  - `src/ros_avoid_controller.py` 第 79 行
- **触发条件**：进程 A 启动失败、CUDA OOM 或 DDS `ROS_DOMAIN_ID` 配置不一致，导致进程 B 一直未收到 `/odom`。
- **问题分析**：退出判断包含 `and STATE["odom_wall"] > 0`，因此在 `odom_wall == 0.0` 时 `while True` 永远不会退出，后台脚本 `for i in $(seq 1 90)` 只能等满后发 `kill`。
- **修复建议**：增加独立的首帧等待超时（例如 `WAIT_FIRST_ODOM_S = 180.0`），超时后打印明确错误日志并以非零码退出。

```python
# 建议修改片段
if STATE["odom_wall"] == 0.0 and (now - t0) > 180.0:
    print("[nav] ERROR: no /odom received within 180 s, exiting", flush=True)
    break
if STATE["odom_wall"] > 0.0 and (now - STATE["odom_wall"]) > 4.0:
    break
```

### P0-07：`nav_planner_node.py` 起点落入致死膨胀区时 A* 无逃脱回退
- **位置**：`src/nav_planner_node.py` 第 172、313–325 行
- **触发条件**：激光新扫出贴近车体的障碍物（如桌腿、茶几角），使机器人当前栅格 `start` 满足 `dist[sy, sx] <= R_LETHAL`（≤ 0.15 m），或其周围 8 邻域全在致死膨胀带内。
- **问题分析**：A* 拒绝进入任何 `dist <= R_LETHAL` 的邻格；第 314 行回退逻辑**仅**尝试平移目标点 `goalc`，从不检查或放宽起点 `start`，于是会反复返回 `NO PATH`、`pure_pursuit([])` 输出 `(0.0, 0.0)` 导致永久原地卡死。
- **修复建议**：当 `start` 落入致死区时，先沿局部距离场梯度向最近的 `dist > R_LETHAL` 单元执行低速脱离，或对 `start` 进行局部搜索放宽至最近安全格作为 A* 起点。

### P0-08：`pure_pursuit()` 大航向偏差与贴近目标点时的速度逻辑缺陷
- **位置**：`src/nav_planner_node.py` 第 200–206 行
- **触发条件**：
  1. 机器人切换目标点（如刚到达 G1 转向 G2），目标在身后，航向误差 `|alpha| ≈ π`；
  2. 距离目标点很近（`0 < dist_goal < 0.28 m` 临界区间或调小 `GOAL_TOL`）。
- **问题分析**：
  - 当 `alpha ≈ ±π` 时，`sin(alpha) ≈ 0`，角速度 `w` 反而接近 0，同时 `v = max(V_MIN, v) = 0.20 m/s` 仍强行向前直行，机器人会**背离目标倒退/驶向墙体**，而不是原地掉头。
  - 第 203 行 `v = min(v, 0.18 + 0.9 * dist_goal)` 被第 204 行 `v = max(V_MIN, v)`（`V_MIN = 0.20`）覆盖，仅在 `dist_goal < 0.022 m` 以下才算生效，减速斜坡基本失效。
- **修复建议**：当 `|alpha| > 1.2 rad`（约 69°）时先低速/原地转向对准前瞻点（`v = 0.0`, `w = copysign(min(W_MAX, 0.9), alpha)`）；接近目标时允许 `v` 降至更小的爬行速度（如 `0.06 m/s`）。

---

## 4. P1 级详细发现（健壮性 / 性能 / 边界隐患 / ROS2 规范）

### 4.1 跨进程 ROS2 通信与 DDS

| 编号 | 文件与行号 | 问题描述与触发条件 | 修复建议 |
|---|---|---|---|
| P1-01 | `src/nav_planner_node.py:50-54`<br>`src/ros_nav_sim.py:113-116,130` | `/map` 与 `/inflated` 使用默认 `VOLATILE` + depth 10，而非 Nav2/RViz2 标准的 `TRANSIENT_LOCAL` + depth 1；`/scan` 使用 `RELIABLE` 而非 `SensorDataQoS`（`BEST_EFFORT`）。未来接入 RViz2 或 Nav2 组件时易出现 QoS 不匹配无法收包。 | 为 `/map`、`/inflated` 显式配置 `QoSProfile(durability=TRANSIENT_LOCAL, reliability=RELIABLE, depth=1)`，为 `/scan` 评估使用 `qos_profile_sensor_data`（两端必须同步修改）。 |
| P1-02 | `src/nav_planner_node.py:212,228,241`<br>`src/ros_nav_sim.py:488-498` | `/map`、`/inflated`、`/plan` 的 `frame_id` 为 `"map"`，但全系统只发布了 `odom -> base_link` 的 `/tf`，缺失 `map -> odom` 静态变换。在 RViz2 中查看时会出现 TF 树断裂，依赖隐式的 `map == odom` 假设。 | 在无全局 SLAM 回环校正前，通过 `StaticTransformBroadcaster` 或 `/tf_static` 发布单位变换 `map -> odom`。 |
| P1-03 | `src/nav_planner_node.py:268-388`<br>`src/ros_avoid_controller.py:75-142`<br>`src/ros_nav_sim.py:609-735`<br>`src/ros_sweeper_sim.py:531-660` | 主循环未包裹 `try ... finally`。一旦发生异常或收到 `SIGINT`/`SIGTERM`，会跳过 `node.destroy_node()`、`rclpy.shutdown()` 与 `sim_app.close()`，可能导致残留 GPU 上下文或 DDS 参与者。 | 统一使用 `try: ... except KeyboardInterrupt: ... finally:` 确保节点销毁与 Isaac Sim 安全退出，并注册 `signal.signal(SIGTERM, ...)` 优雅停机标志。 |
| P1-04 | `src/ros2_preload.py:16-39`<br>各节点 `CORE = os.environ.get(...)` | 当 `ISAACSIM_ROS2_CORE` 未设置或路径错误时，各节点直接拼接 `/humble/...`，直到后续 `import rclpy` 或 `os.listdir('/humble/lib')` 才报晦涩异常；`ros2_preload.py` 还吞掉了全部 4 个失败 `.so` 的 `OSError` 且重复前置 `LD_LIBRARY_PATH`。 | 启动即校验 `CORE` 非空及目录存在，失败抛出带变量名提示的 `RuntimeError`；`verbose` 模式下打印未加载 `.so` 的名称与原因；`LD_LIBRARY_PATH` 去重拼接。 |
| P1-05 | `src/ros_nav_sim.py:92,99,110` | `on_map`、`on_cost`、`on_nav_status` 使用 `except Exception: pass` 宽泛静默吞掉所有异常，JSON 字段缺失或形状不匹配时难以排障。 | 改为捕获具体异常 `(ValueError, json.JSONDecodeError, TypeError)` 并做节流告警日志打印。 |

### 4.2 仿真时钟与控制闭环

| 编号 | 文件与行号 | 问题描述与触发条件 | 修复建议 |
|---|---|---|---|
| P1-06 | `src/ros_nav_sim.py:69-75,614`<br>`src/ros_sweeper_sim.py:68-74,536`<br>`src/nav_planner_node.py:291-293,310` | ① `int((t - int(t)) * 1e9)` 在浮点舍入接近整秒时存在 `nanosec == 1_000_000_000` 越界风险（ROS `Time` 要求 `[0, 999_999_999]`）；② 看门狗与耗时统计 `plan_ms` 使用 `time.time()` 而非单调时钟 `time.monotonic()` / `time.perf_counter()`，受 NTP 校时跳变影响。 | 封装统一 `make_stamp(t)`：用 `total_ns = round(max(0.0, t) * 1e9)` 与 `divmod(total_ns, 1_000_000_000)` 避免进位越界；墙钟间隔和性能计时全部换用 `time.monotonic()` / `time.perf_counter()`。 |
| P1-07 | `src/ros_nav_sim.py:482-485`<br>`src/nav_planner_node.py:64-66` | ① `/odom` 的 `twist.twist` 直接填入指令值 `(v_cmd, w_cmd)` 而非 PhysX 积分后的真实速度，且未填充 `covariance`；② 导航节点 `on_odom` 的四元数转偏航角公式 `atan2(2*w*z, w^2 - z^2)` 假设 `qx = qy = 0`，底盘轻微颠簸俯仰时会引入航向误差。 | `publish_stuff` 可用 `(x - prev_x)/dt` 差分或刚体线速度/角速度发布实际 twist；`on_odom` 改用完整公式 `atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))`。 |
| P1-08 | `src/ros_avoid_controller.py:95` | `rmin = min([r for r in sc.ranges if r < sc.range_max] or [sc.range_max])` 未过滤 `r <= 0.02` 或负值异常测距，错误值 `0.0` 会误满足 `rmin < 0.55` 触发脱困。 | 改为 `if sc.range_min < r < sc.range_max`（至少 `0.02 < r < sc.range_max`），与 `sector_min()` 过滤口径保持一致。 |
| P1-09 | `src/ros_avoid_controller.py:76,128` | 在单线程循环末尾使用阻塞式 `time.sleep(0.1)`，期间无法处理新到达的 `/scan` 与 `/odom`，增加控制时延和队列积压。 | 改用 `node.create_timer(0.1, control_cb)` 配合 `rclpy.spin(node)`，或基于 `monotonic()` 节拍调用非阻塞 `spin_once`。 |
| P1-10 | `src/ros_nav_sim.py:664-667`<br>`src/ros_sweeper_sim.py:587-589` | 运动学回退分支中 `ops[0]`/`ops[1]` 依赖隐式 XformOp 顺序，且刚体切 `kinematicEnabled=True` 后未解除关节驱动，PhysX 子关节可能与父体运动学覆盖发生冲突。 | 按 `op.GetOpType()` 查找 translate/orient 操作符；或者若仅作为启动异常保护，应明确日志报错并中止而非静默切换为非物理轨迹。 |

### 4.3 2D 占据栅格建图与 A* 规划

| 编号 | 文件与行号 | 问题描述与触发条件 | 修复建议 |
|---|---|---|---|
| P1-11 | `src/nav_planner_node.py:88-108` | `integrate_scan()` 注释写为 Bresenham，实际是固定步长 `s * RES` 采样：斜向射线可能跳过薄角或对同一栅格重复累加 `LO_FREE`；且 `r < rmax - 0.02` 会丢弃打满量程的射线，导致空旷走廊远处无法及时被清除为自由区；此外未检查 `/scan` 与 `/odom` 的时间戳差，快速旋转时可能产生地图重影。 | 替换为标准整数 Bresenham 光线追踪（确保每条射线每格只更新一次）；对 `r >= rmax - 0.02` 仅做 `FREE` 更新不做 `OCC` 更新；校验 `abs(scan_t - odom_t)`，超阈值时跳过或插值位姿。 |
| P1-12 | `src/nav_planner_node.py:117,179,217-218` | **占据阈值不一致**：`build_costmap()` 与 `occupancy_msg()` 均以 `logodds > 0.60` 判为占据，而 `astar()` 第 179 行在 `logodds > 0.30` 即硬阻断。结果是 `(0.30, 0.60]` 区间在 `/map` 上显示为白色“空闲”，但 A* 却拒绝穿越且没有膨胀缓冲。 | 统一抽取常量 `LO_OCC_THRESH = 0.60`、`LO_KNOWN_THRESH = 0.30`，三处共用同一判定口径。 |
| P1-13 | `src/nav_planner_node.py:284-289,334-336` | ① `build_costmap()` 在**每帧循环**（甚至无新扫描、`all_done=True` 后）都运行纯 Python 25,600 格 BFS；② 若返回 `NO PATH`，`plan_pts` 被清空，下一帧无视地图未变化再次以 20 Hz 反复跑 A* + 289 格回退。 | 仅在 `sim_t != last_map_t`（地图更新）时重算 `build_costmap()`；`NO PATH` 时也更新 `last_plan_t = sim_t`，遵守 `REPLAN_DT` 退避节流。 |
| P1-14 | `src/nav_planner_node.py:115-138` | `build_costmap()` 使用 8 邻域等权 BFS（切比雪夫距离），导致角点膨胀距离是正交方向的 `√2` 倍（致死带对角线实际约 `0.212 m` 而非 `0.15 m`，软代价带约 `0.495 m` 而非 `0.35 m`）；同时纯 Python 队列性能偏弱（建议用 `scipy.ndimage.distance_transform_edt` 或预计算欧氏卷积核）。 | 使用欧氏距离场（或仅对 4 邻域做 BFS / 分层距离变换），使圆角膨胀与机器人圆形底盘半径 `0.17 m` 物理匹配。 |
| P1-15 | `src/nav_planner_node.py:168-183` | A* 允许斜向穿角（当 `(i+1,j)` 与 `(i,j+1)` 同为致死障碍时仍可斜跳 `(i+1,j+1)`），且对角代价 `1.414` 略小于 `math.sqrt(2)`（`1.41421356`），理论上微弱破坏欧氏启发函数的一致性/可采纳性。 | 使用 `math.hypot(1.0, 1.0)` 作为斜向步长，并在扩展斜向邻居时检查相邻两个正交格均非致死障碍。 |
| P1-16 | `src/nav_planner_node.py:302-308,327-328` | ① 障碍入侵检测只检查 `plan_pts[:12]`（路径**开头** 12 个点），当机器人已走到路径后半段时，前方新扫出障碍无法触发即时重规划；② `cells[::3] + [cells[-1]]` 在 `len(cells) % 3 == 1` 时重复追加终点，且回退规划到替代格时第 328 行仍强制追加障碍物内的原始 `(gx, gy)`。 | 先找到距机器人最近的路点索引 `idx`，再检查 `plan_pts[idx:idx+12]`；仅在规划目标确实为原目标且去重后追加 `(gx, gy)`。 |

### 4.4 渲染、脚本与工程健壮性

| 编号 | 文件与行号 | 问题描述与触发条件 | 修复建议 |
|---|---|---|---|
| P1-17 | `src/ros_nav_sim.py:252,258,509-510,676-680`<br>`src/ros_sweeper_sim.py:470-471,598-602` | ① 桌腿与椅腿仅作可视化 `box()` 未挂 `CollisionAPI`（2D 解析 LiDAR 却把 0.42 m 高的桌面/椅面当作整高 AABB 阻挡）；② 字体路径硬编码 `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`，缺少回退机制；③ `trail` 列表随帧无限增长且每帧重写整个 USD `BasisCurves`，长时运行开销达 `O(N²)`。 | 为桌腿/椅腿添加真实碰撞或明确说明简化模型；字体加载包裹 `try/except OSError` 回退 `ImageFont.load_default()`；轨迹按最小位移采样（如移动 > 0.03 m 再追加）并限制上限点数。 |
| P1-18 | `src/run_all_nav_v3.sh:3,29,36,51,70`<br>`src/run_all_closed_loop.sh:3,28,35,50,69` | ① `export ROS_DOMAIN_ID=77` 覆盖了调用方环境变量；② `rm -rf "$OUT"` 无保护直接清空历史实验目录；③ `pgrep -f` 在多用户主机上可能误匹配他人进程，且脚本缺少 `trap` 清理后台子进程；④ `ffmpeg` 失败后仍继续生成报告；⑤ `set +u` 关闭了未绑定变量检测。 | 改为 `export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}`；使用 `$!` 记录真实子进程 PID 并加 `trap cleanup EXIT`；`OUT` 采用带时间戳子目录或交互确认；校验 `ffmpeg` 退出码。 |

> 补充说明：`src/report_gen_nav_v3.py:32` 与 `src/report_gen_v2.py:32` 调用外部 `subprocess.check_output(['date', ...])`，在非 GNU/Windows 环境会失败，且 `report_gen_nav_v3.py:50` 的 `float(sim.get('frames',900))/float(sim.get('fps',30))` 未防范 `fps == 0`。建议改为标准库 `datetime.now().strftime(...)` 并添加安全除法保护。

---

## 5. P2 级发现（代码规范 / 可维护性 / 硬编码 / 重复代码）

| 编号 | 位置 | 问题描述 | 本轮状态 |
|---|---|---|---|
| P2-01 | `src/ros_nav_sim.py:41,66,367,384,596`<br>`src/ros_sweeper_sim.py:41,65,328,345,519` | 未使用导入与死变量：`omni.graph.core`、`Twist as _Twist`、`trail_pts`、废弃的顶层 `XF` 缓存、`last_cmd_t`。 | **已清理** |
| P2-02 | `src/nav_planner_node.py:384`<br>`src/ros_avoid_controller.py:138`<br>`src/ros_nav_sim.py:729`<br>`src/ros_sweeper_sim.py:654`<br>`src/report_gen_*.py:12,64/68` | `open()` 未显式指定 `encoding="utf-8"`；`report_gen_*.py` 中 `json.load(open(p))` 未关闭文件句柄。 | **已修复** |
| P2-03 | `src/*.py` 关键纯算法与辅助函数 | 缺少中文 Docstring 与类型注解，不利于二次开发与静态检查。 | **已补充** |
| P2-04 | `src/ros_avoid_controller.py:54-60` | `sector_min` 未防护 `angle_increment == 0` 除零与空 `ranges`，且空扇区返回魔法数 `9.9`。 | **已加除零保护**（保留 `9.9` 返回值避免改变现有行为，建议后续改为 `scan.range_max`） |
| P2-05 | `src/nav_planner_node.py:141` | `astar(start, goal, dist, occ)` 参数 `occ` 未使用（内部直接读全局 `logodds`）。 | 保留签名待后续重构 |
| P2-06 | `src/nav_planner_node.py:186` | 父节点编码 `i | (j << 16)` 隐式限制地图宽度 `< 65536`（当前 160 安全，但缺少断言或二维数组说明）。 | 仅记录 |
| P2-07 | `src/ros_nav_sim.py:438-464`<br>`src/ros_sweeper_sim.py:399-425` | `USE_PHYSX["v"]` 恒为 `False`，使 `laser_scan()` 中约 20 行 PhysX 射线分支成为不可达死代码。 | 仅记录 |
| P2-08 | `src/ros_nav_sim.py:198,233`<br>`src/ros_sweeper_sim.py:162,197` | `mat_green` 材质定义未绑定任何模型；`FURN` 列表只追加不读取。 | 仅记录（不改动 USD 场景 prim 树） |
| P2-09 | `src/ros_nav_sim.py` vs `src/ros_sweeper_sim.py`、`report_gen_*.py`、`run_all_*.sh` | 大量重复代码（两份仿真脚本重复度约 85%，两份报告/启动脚本重复度约 90%），维护成本高。 | 仅记录，建议抽离 `sim_common.py` |
| P2-10 | `src/nav_planner_node.py:29-46` 等 | 超参数集中硬编码在模块顶层（含 `GOALS`、`W_GAIN`、`V_MAX`、`LOOKAHEAD`、`ROS_DOMAIN_ID 77` 页脚字符串、`570.211.01` 报告文案），缺少 YAML/Dataclass 配置管理。 | 仅记录 |
| P2-11 | `src/nav_planner_node.py:9-26,268`<br>`src/ros_avoid_controller.py:13-30,75` | 模块顶层直接执行 `rclpy.init()` 与 `while True` 死循环，导致无法直接 `import` 纯算法函数进行单元测试；另有多模块单行多 `import`（PEP 8）。 | 仅记录（当前测试通过 AST 安全抽取源码真实函数实现零侵入验证） |

> 附注：源码注释中记录 PhysX 实测 `8.75 deg/frame vs 16.8 deg/frame commanded`，二者实际比值为 `52.1%`（对应 `1/0.521 ≈ 1.92`），与注释写的 `~0.49` 及 `W_GAIN = 2.05` 存在轻微近似偏差，建议复测标定后同步文档表述。此外 `ros_sweeper_sim.py` 仍保留跟随偏航角的候选机位切换（v3.2 已在 `ros_nav_sim.py` 升级为固定世界方位角高空云台），且缺少椅腿可视化几何体。

---

## 6. 本轮已直接落地的安全改动

在不改变核心算法逻辑、接口签名与对外行为的前提下，已完成以下低风险改动：

1. **`src/nav_planner_node.py`**：
   - `w2c()` 与 `integrate_scan()` 使用 `math.floor` 替代 `int()`，修复地图负边界外坐标向零截断误判入界的问题；
   - `integrate_scan()` 与目标回退循环增加 `None` 边界防护，避免机器人/目标越界引发 `TypeError`；
   - 补充核心算法函数中文 Docstring 与类型注解，输出 JSON 显式指定 `encoding="utf-8"`。
2. **`src/ros_avoid_controller.py`**：
   - `sector_min()` 增加 `angle_increment == 0` 与空 `ranges` 防护（保持原空扇区返回值 `9.9` 不变）；
   - 补充中文 Docstring 与类型注解，输出 JSON 显式指定 `encoding="utf-8"`。
3. **`src/ros_nav_sim.py` & `src/ros_sweeper_sim.py`**：
   - 清理确认未使用的导入与死变量：`omni.graph.core`、`Twist as _Twist`、`trail_pts`、顶层冗余 `XF`、`last_cmd_t`；
   - 为纯辅助函数 `sim_stamp`、`_ray_box`、`laser_scan_analytic` 补充中文 Docstring 与类型注解，输出 JSON 显式指定 `encoding="utf-8"`。
4. **`src/ros2_preload.py`、`src/report_gen_nav_v3.py`、`src/report_gen_v2.py`**：
   - 补充中文 Docstring 与类型注解；
   - 修复 `report_gen_*.py` 的 `load()` 文件句柄未关闭隐患，并显式指定 `encoding="utf-8"`。

---

## 7. 脱敏与安全核查

- 已检查全部新增与现有文件：未发现本机绝对路径、服务器 IP、真实姓名、私人邮箱或账号凭据。
- `docs/nav_v3_report.md`、`docs/ros2_closed_loop_report.md` 与 `report_gen_*.py` 仅包含通用 GPU 型号（RTX 5090）与驱动版本号（`570.211.01`），不含个人身份信息；但作为公开仓库建议后续将其替换为动态查询输出。

---

> **修复进展更新（2026-12-26）**：第一批 P0/P1 修复已全部落地并通过离线回归测试与 GitHub Actions CI 配置：`P0-01`（`run_all_*.sh` 路径修正 + `src/ros2_env.sh.example`）、`P0-02`（`hist maxlen=256`、`reversed(hist)`、脱困墙钟上限放宽至 `30.0 s` 及 `rmin` 过滤 `<= 0.02`）、`P0-03`（`drain_callbacks` 有界排干就绪队列）、`P0-04`（`math.floor` + `None` 判空）、`P0-05`（`sanitize_cmd_vel` 过滤 `NaN`/`Inf` 并限幅）、`P0-06`（首帧 `/odom` 180 s 超时日志退出）、`P0-07`（`plan_with_fallback` 起点/目标膨胀区逃脱回退）、`P0-08`（`pure_pursuit` `|α| > 1.2 rad` 原地转向保护）。其余 P1/P2 项保留供后续按路线图推进。

---

## 8. 后续修复路线建议

1. **第一批（修复开箱阻断与崩溃风险）**：修正 `src/run_all_*.sh` 路径并补充 `ros2_env.sh.example`；为 `on_cmd` 加 `isfinite`/限幅；为进程 B 增加首帧 `/odom` 超时与 `try/finally`；修复 `ros_avoid_controller.py` 的 `maxlen=256`、`reversed(hist)` 与脱困墙钟限制。
2. **第二批（控制与规划质量提升）**：仿真端有界排干 `spin_once` 回调；统一 `LO_OCC_THRESH`/`LO_KNOWN_THRESH`；实现真实整数 Bresenham、仅地图变化时更新代价层、A* 禁止斜向穿角与起点安全逃脱；改进 `pure_pursuit` 大角度原地转向与 `plan_pts[idx:idx+12]` 动态遮挡检测。
3. **第三批（架构演进与工程化）**：将 `nav_planner_node.py` 等入口逻辑移入 `if __name__ == "__main__":`；抽离 `sim_common.py` 与 YAML 配置；引入 `TRANSIENT_LOCAL` QoS 与 `map -> odom` 静态 TF。
