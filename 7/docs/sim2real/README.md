# Sim2Real：上真机前要测什么、要改什么（`make blind`）

`make blind` 的参数是按 SIM 练习场地调的，直接搬到 REAL 大概率会失败，主要有三个原因：

1. **SIM 场地被放大了一倍。** [`arena.json`](../../config/static/arena.json) 写明 SIM 场地是按照片布局把 XY 放大 2 倍得到的（机器人尺寸不变），而且“不是实测的场地”。[`blind/config.yaml`](../../blind/config.yaml) 开头也写了：标 `(scale)` 的参数按 SIM 调，**REAL 场地大约只有一半大**。门、走廊、房间都会变小，机器人却一样大。
2. **REAL 模式的牌子尺寸来自 [`config/real_mission.yaml`](../../config/real_mission.yaml)。** `USE_SIM_TIME=false` 时，标签对照表和 `markers.black_square_m` 都从这里读；`camera.marker_side_m` 为 `null` 时就用它。实测黑色方块边长约 **0.12 m**（2026-12-10，已填入）。SIM 的牌子模型仍是 0.18 m，两者不再相同。见 [`blind_search.py:113`](../../blind/blind_search.py#L113)。
3. **相机测距依赖两个只能实测的量。** 牌子的位置来自单目 PnP，PnP 的距离和**牌子边长**、**相机焦距**都成正比。这两个量差 10%，牌子的位置就差 10%，门口位姿和停车位也跟着偏。

本文按优先级标注：

| 标注 | 含义 |
|---|---|
| **P0** | 不改跑不起来 |
| **P1** | 不改大概率失败 |
| **P2** | 改了能提高成功率 |

---

## 1. 需要实地测量的数据

带上卷尺。能在 RViz 里量的（地图上的门宽等）也量一遍，和卷尺结果对照。

### A. 场地几何

| # | 测什么 | 怎么测 | 影响的参数 |
|---|---|---|---|
| A1 | 每个**门洞的净宽**（门框到门框），记最窄的 `w_door` | 卷尺；再在 RViz 的 `/map` 上量一次（地图上的门会窄 1–2 格） | `pocket_opening_radius` |
| A2 | **走廊最窄处的净宽** `w_corr` | 卷尺 | `pocket_opening_radius`、Nav2 膨胀半径、`candidate_max_cost` |
| A3 | 每个房间的**内部宽度** `w_room`（侧墙到侧墙）和**深度** `d_room`（后墙到门框线） | 卷尺 | `side_clearance`、`back_clearance`、`door_clearance`、`side_cap`、`room_min_area` |
| A4 | 相邻房间**中心之间的距离** `s_room`（取最小值） | 卷尺 | `room_match_radius` |
| A5 | 门外那段走廊的**纵深**（从门框线到对面墙） | 卷尺 | `max_outside`、`outside_margin` |
| A6 | **墙高**、墙面材质（会不会反光、是否透光） | 目测 + 卷尺 | 判断 LiDAR 能否稳定扫到墙 |

### B. 牌子

| # | 测什么 | 怎么测 | 影响的参数 |
|---|---|---|---|
| B1 | **每一块**牌子 ArUco 黑色方块的边长 `s_marker`（不是整块板子） | 卷尺，量到毫米；每块都量，看是否一致 | `camera.marker_side_m`（**P0**） |
| B2 | 整块板子的边长 | 卷尺 | `min_gain`（远处一块板子能占几条射线） |
| B3 | 牌子中心离地高度；是否**贴在墙上**；是否贴在后墙正中 | 卷尺、目测 | PnP 的可视条件；改用 LiDAR 测距的前提（§5.4） |
| B4 | 字典和 id（应为 `DICT_4X4_50`，id 7 / 23 / 42 或助教给的新 id） | 助教确认；`make check` 实际读一次 | `real_mission.yaml` |

### C. 相机

| # | 测什么 | 怎么测 | 影响的参数 |
|---|---|---|---|
| C1 | 有没有 `camera_info`，内参 K 是否非零，分辨率是否和解码后的图像一致 | `ros2 topic echo /<robot>/camera/camera_info --once`，并对比 `camera/video_raw` 的 width/height | 决定用真实内参还是 `hfov_deg` 回退 |
| C2 | 若没有可靠的 `camera_info`：标定内参，或至少测水平视场角 | 推荐 `camera_calibration` 棋盘格标定。简易法：贴一把尺，在距离 D 处读出画面左右边缘覆盖的宽度 W，`hfov = 2·atan(W / 2D)` | `camera.hfov_deg`、`camera_info` |
| C3 | **可靠识别距离**：正对牌子，从 0.5 m 起每 0.25 m 测一次，记录检测成功率 ≥ 90% 的最远距离 | `make decode` + `make check` 或 RViz 看标注图像 | `coverage.max_range` |
| C4 | **可靠识别角度**：固定 1 m，左右各转 10°、20°…，记录成功率 ≥ 90% 的最大斜视角 | 同上 | `coverage.max_incidence_deg` |
| C5 | **PnP 距离误差**：在 C3 的各个距离上，比较 PnP 距离和卷尺距离 | 在 `observe()` 处打日志；或看 `blind/results` 里的 `sensor_check` | 检验 B1、C1/C2 是否正确 |
| C6 | **图像延迟**：图像时间戳和实际时刻差多少 | 机器人转动时观察画面滞后；或比较 image stamp 和 `now` | `dwell_s`、静止阈值 |
| C7 | 场地灯光：有没有逆光、反光、阴影 | 在每个门口都读一次牌子 | 选门口位姿时注意避开 |

### D. 激光雷达与建图

| # | 测什么 | 怎么测 | 影响 |
|---|---|---|---|
| D1 | 雷达扫描平面的高度是否低于墙高、能否扫到牌子所在的墙 | 卷尺量雷达离地高度；RViz 看 `/scan` | PARK 的 LiDAR 测距；§5.4 改用 LiDAR 测距的前提 |
| D2 | 雷达打到**黑色**牌子时有没有缺点（黑色吸收红外） | RViz 里放大看牌子处的 `/scan` 点 | PARK 要求 ±3° 内至少 2 个有效点 |
| D3 | 1 m、2 m 处的测距误差 | 对着墙，和卷尺比 | PARK 里 0.3 m 一致性阈值是否合适 |
| D4 | 建出来的地图质量：门有没有被画窄、墙有没有重影 | `make mapping` + teleop 跑一圈，在 RViz 里看 | `pocket_opening_radius`；必要时调 RTAB-Map |

### E. 机器人与导航

| # | 测什么 | 怎么测 | 影响 |
|---|---|---|---|
| E1 | Nav2 实际到点误差（位置、朝向） | 发 5–10 个目标，用 `make pose` 比较 | `position_tolerance_m`、`heading_tolerance_rad` |
| E2 | 能否稳定穿过最窄的门 | teleop 和 Nav2 各试一次 | Nav2 `body_radius_m`、`obstacle_cost_radius_m` |
| E3 | 完成一次搜索大约要多久；比赛或考核允许多长时间 | 计时 | `search_timeout_s`、`goal_timeout_s` |

### 测量记录表（复制后填写）

| 项目 | 测量值 | 备注 |
|---|---|---|
| `w_door`（最窄门洞） |  |  |
| `w_corr`（最窄走廊） |  |  |
| 各房间 `w_room × d_room` |  |  |
| `s_room`（最近的两个房间中心距离） |  |  |
| 门外走廊纵深 |  |  |
| 各牌子黑色方块边长 `s_marker` | 约 0.12 m | 2026-12-10 实测，已填入 `real_mission.yaml` |
| 板子边长 |  |  |
| `camera_info` 是否可用 / 分辨率 |  |  |
| 水平视场角 `hfov` |  |  |
| 可靠识别距离 / 角度 |  |  |
| PnP 距离误差（1 m / 2 m） |  |  |
| 图像延迟 |  |  |
| 雷达在牌子处是否有缺点 |  |  |
| Nav2 到点误差 |  |  |

---

## 2. 必须修改的参数（P0）

| 文件 | 参数 | 改成 |
|---|---|---|
| [`config/real_mission.yaml`](../../config/real_mission.yaml) | `target_fruit` | 助教分配的目标（现在是 `null`，程序会报错） |
|  | `marker_id_to_fruit`、`marker_dictionary` | 助教给的真实对照表（B4） |
| [`config/real_mission.yaml`](../../config/real_mission.yaml) | `markers.black_square_m` | 已填 `0.12`（B1 实测）。`camera.marker_side_m` 保持 `null`，填了数值会同时覆盖 SIM |
| `.env` | `USE_SIM_TIME` | `false` |
|  | `ROS_LOCALHOST_ONLY` | 通常为 `0`：要和机器人跨机通信（SIM 用的 `1` 只允许本机通信；以助教要求为准） |
|  | `ROBOT_NAME`、`ROS_DOMAIN_ID` | 助教分配的机器人名（`tb_<NAME>`）和 DDS 域号 |

如果几块牌子的尺寸不一样，`marker_side_m` 只能填一个值。差多少比例，PnP 距离就差多少比例，见 §5.4。

---

## 3. 随场地尺寸调整的参数（P1）

下表“半尺寸估计”是把 SIM 的几何除以 2 得到的，**没有实测**，只能当作起点。最终以 §1 的测量值代入“约束”一列为准。

按 SIM 尺寸除以 2，REAL 场地大致是这样：

| 量 | SIM | 半尺寸估计 |
|---|---|---|
| 门洞宽 | 0.95–1.05 m | 约 0.48–0.53 m |
| 走廊最窄 | 1.9 m | 约 0.95 m |
| 房间宽 × 深 | 1.05–2.05 × 1.7 m | 约 0.53–1.03 × 0.85 m |
| 相邻房间中心距 | 约 1.8 m | 约 0.9 m |

机器人在 Nav2 里的占地是 0.30 m × 0.30 m（`body_radius_m 0.13` + `body_clearance_m 0.02`），不随场地缩小。

| 参数（[`blind/config.yaml`](../../blind/config.yaml)） | SIM 值 | 作用 | 约束（用 §1 的测量值表示） | 半尺寸起点 |
|---|---|---|---|---|
| `coverage.pocket_opening_radius` | 0.6 | 开运算圆盘半径：分走廊和房间 | `w_door/2 < r < w_corr/2`，取中间。太小：圆盘能进门，房间被并进走廊；太大：走廊断开 | 0.30–0.35 |
| `coverage.room_min_area` | 0.5 | 口袋多大才算房间 | 小于最小房间切出来的口袋面积，约 `w_room × (d_room − r)`；大于门边碎片 | 0.12–0.15 |
| `coverage.pocket_min_area` | 0.15 | 比它小的口袋直接丢掉 | 要明显小于 `room_min_area` | 0.04 |
| `coverage.room_match_radius` | 0.8 | 地图变化后，中心多近算同一个房间 | `< s_room / 2` | 0.35–0.40 |
| `coverage.candidate_spacing` | 0.20 | 候选站位间距 | 场地小，可以更密；计算量约与 1/间距² 成正比 | 0.10–0.15 |
| `room.side_cap` | 2.0 | 侧向能走多远就认为“出门到走廊了” | 大于房间里侧向最长自由距离（≈ `w_room` 减去牌子到侧墙的距离），小于门外沿走廊方向的自由距离 | 1.0 |
| `room.outside_margin` / `min_outside` / `max_outside` | 0.45 / 0.30 / 1.00 | 门口位姿离门框线多远 | `max_outside` < 门外走廊纵深 − 0.3；同时要满足 `view_max_cost`（§4） | 0.30 / 0.20 / 0.60 |
| `room.back_clearance` | 0.45 | 停车时机器人中心离后墙至少多远 | `back + door ≤ d_room`，否则退化成停在 `t_door/2` | 0.30 |
| `room.door_clearance` | 0.30 | 停车时在门框线内至少多远 | 同上 | 0.25 |
| `room.side_clearance` | 0.30 | 停车时离两侧墙至少多远 | `2 × side_clearance ≤ w_room`，否则**找不到停车位、任务停止**；也不要小于 0.15（Nav2 占地半宽） | 0.18–0.20 |
| `room.fallback_view_distance` | 2.0 | 找不到门框线时，在牌子前多远停 | 约门外走廊中间 | 1.0 |
| `room.fallback_park_from_wall` | 0.8 | 找不到门框线时，停在离墙多远 | 约 `d_room/2` | 0.40 |

> 最需要先核对的是 `side_clearance`。以半尺寸估计，最窄的房间宽约 0.53 m，而现值 0.30 要求宽度 ≥ 0.60 m，`park_pose()` 会返回 None，任务在最后一步停止。

---

## 4. Nav2 参数（P1）

`make nav` 启动时，[`launch/nav.launch.py`](../../launch/nav.launch.py) 读取 [`config/nav_tuning.yaml`](../../config/nav_tuning.yaml) 里的 11 个数，填进 [`config/static/nav2.yaml`](../../config/static/nav2.yaml) 的 `$(var ...)` 占位符。`static/` 里其余参数是课程固定的。

调参前要知道一个前提：全局路径来自 [`exercises/planner.py`](../../exercises/planner.py) 的 A*，规则是“先步数最少，步数相同时再比代价和”。所以：
- 路径**不会**主动远离墙，会贴着“不可通过区”的边缘走；
- 膨胀代价主要决定两件事：哪些格子不可通过（≥ 253），以及控制器离墙多近时开始减速。

### 4.1 `nav_tuning.yaml`

| 参数 | 现值 | 影响 | REAL 建议 |
|---|---|---|---|
| `body_radius_m` + `body_clearance_m` | 0.13 + 0.02 | 方形占地的半宽（0.15 m）：代价地图里离墙比这更近不可通过；碰撞检测和 collision monitor 也用它 | 先实测机器人外形（E）。约束：**最窄门宽 / 2 − 半宽 ≥ 约 0.05 m**。门约 0.48 m 时半宽最多约 0.19，现值可以，**不要再加大 clearance**。方形占地原地转身时，角扫过的半径是 半宽 × √2 ≈ 0.21 m |
| `obstacle_cost_radius_m` | 0.55 | 膨胀范围 | 半尺寸场地的走廊约 0.95 m，现值意味着整条走廊都在膨胀区内。建议 0.35–0.40，并按 §4.2 同步改盲搜的代价门槛 |
| `obstacle_cost_decay_factor` | 3.0 | 代价随离墙距离衰减的快慢；RPP 的减速也用它 | 半径缩小时调到 4–5，让代价离墙稍远就降下来 |
| `slowdown_distance_m` | 0.4 | 离障碍多近开始减速（必须 ≤ 膨胀半径） | 窄场地里机器人几乎总在 0.4 m 以内，会一直慢速爬行。建议 0.25 |
| `max_speed_mps` | 0.18 | 最大线速度 | 第一次上机用 0.12–0.15：图像模糊少，建图更稳 |
| `max_turn_rate_radps` | 0.5 | 最大角速度（`Spin` 行为、原地转向、velocity smoother 都用它） | 0.35–0.4，减少运动模糊和扫描匹配失败。**降低后要同时改 §4.3 的 `movement_time_allowance`** |
| `path_lookahead_m` | 0.3 | 纯追踪的前视距离 | 过窄门时切角太多就降到 0.2–0.25；太小会左右摆 |
| `goal_position_tolerance_m` / `goal_heading_tolerance_rad` | 0.10 / 0.15 | Nav2 判定“到了” | 真机常常到不了点时放宽到 0.12 / 0.20。必须**小于**盲搜的 `mission.position_tolerance_m 0.25` / `heading_tolerance_rad 0.35`，否则 Nav2 报成功、盲搜自己的到位检查却失败 |

### 4.2 与盲搜代价门槛的耦合

`coverage.candidate_max_cost` 和 `room.view_max_cost` 卡的是 **Nav2 代价值**（0–98），不是距离。代价和离墙距离的对应关系由 [`config/nav_tuning.yaml`](../../config/nav_tuning.yaml) 决定。现在两个都是 45，在 SIM 的膨胀设置下大约等于“离墙 ≥ 0.41 m”。

下表用和 [`grid.inflate()`](../../blind/grid.py) 相同的公式计算（内切半径 0.15 m）：

| `obstacle_cost_radius_m` / `obstacle_cost_decay_factor` | 0.20 m | 0.25 m | 0.30 m | 0.35 m | 0.41 m | 0.50 m |
|---|---|---|---|---|---|---|
| 0.55 / 3.0（现值） | 84 | 72 | 62 | 53 | 45 | 34 |
| 0.40 / 3.0 | 84 | 72 | 62 | 53 | 0 | 0 |
| 0.35 / 5.0 | 76 | 59 | 46 | 36 | 0 | 0 |

以半尺寸估计，走廊最窄约 0.95 m，中线离墙只有约 0.47 m。保持 45 的话：
- 候选站位只剩走廊中线附近很窄的一条；
- 房间里一个候选都没有（房间中线离墙 ≤ 0.26 m）；
- 门口位姿也很容易因为代价超标被拒绝。

两种改法，选一种：

1. **不动 Nav2，提高门槛**：
   - `candidate_max_cost` 改到 60–62，约等于离墙 ≥ 0.30 m；
   - `view_max_cost` 同步改。
2. **缩小膨胀半径**：
   - `obstacle_cost_radius_m` 改到 0.35–0.40，路径会更贴近中线外侧，窄门更容易过；
   - 再按上表把两个 `max_cost` 设到对应约 0.25–0.30 m 的代价。

注意：`slowdown_distance_m` 要保持 ≤ `obstacle_cost_radius_m`。

无论选哪种，都在 RViz 里看一眼 `/global_costmap/costmap`：最窄的门中线必须 < 99（话题里 0–100 的刻度，99 对应 Nav2 的 253，即不可通过）。门口位姿附近要有 ≤ `view_max_cost` 的格子。

### 4.3 `static/nav2.yaml` 里值得注意的参数（改之前先问助教）

| 参数 | 现值 | 为什么要注意 |
|---|---|---|
| `progress_checker.movement_time_allowance` | 10 s（要求 ≥ 0.05 m 位移） | 原地转向不算位移。角速度降到 0.3 rad/s 时，转 180° 约要 10.5 s，会被判“卡住”而导航失败。降角速度时把它加到 15–20 s |
| RPP `max_allowed_time_to_collision_up_to_carrot` | 1.0 s | 窄门、窄房间里可能频繁“预计碰撞”而停下 |
| `collision_monitor` 的 Stop 多边形 | 等于占地，提前 1.0 s 停 | 停车位离后墙很近时，接近过程会被减速到停。`room.back_clearance` 不要小于 占地半宽 + 约 0.1 m |
| 代价地图 `resolution` | 0.05（全局） | 盲搜代码默认地图分辨率是 0.05（`CameraCoverage(0.05, ...)`），**不要改** |
| 行为树 [`student_navigation.xml`](../../config/static/student_navigation.xml) | 只有“规划 → 跟随”，没有恢复 | 恢复由盲搜自己做（`recovery` 节），Nav2 失败会直接返回，这是预期行为 |

[`config/amcl_tuning.yaml`](../../config/amcl_tuning.yaml) 在盲搜里用不到：`make mapping` 会停掉 AMCL。

### 4.4 调整顺序

1. 测量机器人外形、最窄的门和走廊（A1、A2、E）。
2. 定占地和膨胀：`body_*`、`obstacle_cost_radius_m`、`obstacle_cost_decay_factor`、`slowdown_distance_m`。
3. `make mapping` + `make nav`，在 RViz 里看 `/global_costmap/costmap`：最窄门的中线能否通过，门外有没有满足 `view_max_cost` 的格子。
4. 按 §4.2 的代价曲线重算 `candidate_max_cost` / `view_max_cost`。
5. 降速，同时调大 `movement_time_allowance`。
6. 用 RViz 的 2D Goal Pose 发 5–10 个单点目标，用 `make pose` 记录到点误差（E1），再定两组容差。

---

## 5. 相机与视觉（P1）

### 5.1 内参

- `camera_info` 可用、K 非零、分辨率和解码图像一致时，程序会自动用它（日志里会打印 `Camera intrinsics from WxH camera_info`）。
- 否则会回退成按 `camera.hfov_deg = 60` 构造的理想针孔模型。这时 **hfov 在 60° 附近每差 1°，焦距大约差 2%，PnP 距离也差约 2%**。请用 C2 的实测值替换 `hfov_deg`，最好直接做一次标定。

### 5.2 可视范围

| 参数 | SIM 值 | 怎么改 |
|---|---|---|
| `coverage.max_range` | 3.0 | C3 实测的可靠识别距离，留 10–20% 余量 |
| `coverage.max_incidence_deg` | 50 | C4 实测的最大斜视角，留 5–10° 余量 |
| `coverage.fov_fraction` | 0.8 | 画面边缘识别不稳（畸变、模糊）时调小 |
| `coverage.min_gain` | 2.0 | 约等于“板子在 `max_range` 处张开的角度 ÷ 2°”，用 B2 板子边长算 |

`vision.sighted_max_*`（4 m / 75°）和 `vision.estimate_max_*`（3.5 m / 60°）见 §7。如果 C3/C4 的实测值明显更小，这两组也应该跟着降，否则会把读不清的远处观测也当作“看清了”。

### 5.3 时序

| 参数 | SIM 值 | 怎么改 |
|---|---|---|
| `mission.dwell_s` | 1.0 | 至少等于“图像延迟（C6）+ 3 帧时间”，REAL 建议 1.5–2.0 |
| `camera.still_linear_mps` / `still_angular_radps` | 0.03 / 0.15 | 一般不用改；里程计噪声大、静止时也超阈值的话略调大 |
| `camera.coverage_max_turn_radps` | 0.6 | 比 Nav2 最大角速度 0.5 还大，所以转动时也会记覆盖。REAL 画面有运动模糊的话，降到 0.3 |
| `mission.confirm_timeout_s` | 10 | 帧率低时适当加大 |

### 5.4 牌子尺寸不确定时（P1 / P2）

PnP 的**方向**和**朝向**与牌子尺寸无关，只有**距离**随尺寸成比例变化。所以：

- **尺寸统一、已实测**：填进 `marker_side_m` 即可。
- **尺寸不确定或各不相同**：建议改代码，让 PnP 只提供方向（加上 id 和朝向），距离改由“沿相机方向在 SLAM 地图上做射线投射、碰到的墙”给出。PARK 阶段原本就是“相机给方向、LiDAR 给距离”，这样改等于把同一思路提前到 EXPLORE 和门口确认。
  - 前提：牌子贴在墙上，且墙在雷达扫描平面内（B3、D1）。
  - 附带的诊断：用 `射线距离 / PnP 距离 × marker_side_m` 反推每块牌子的实际尺寸，写进结果文件。真机跑一次，就能知道几块牌子是否一样大。
- 现在 PARK 的融合规则是：相机与 LiDAR 距离相差 > 0.3 m 时**退回用相机位置**。尺寸偏差较大时，这条规则反而会选错。改成射线测距后，这里应改为“不一致就停下报错”。

---

## 6. 雷达与建图（P2）

- **D2 有缺点时**（黑色牌子吸收红外）：PARK 的 `lidar_range_towards()` 在 ±3° 内只要不足 2 个有效点就返回 None，只用相机位置。牌子处缺点严重的话，可以把 `park.lidar_half_width_deg` 从 3° 放宽到 5°，扫到牌子两侧的墙。
- **D4 地图把门画窄**：`pocket_opening_radius` 的下限要按**地图上**的门宽算，不要用卷尺量的门宽。
- RTAB-Map 的 `Grid/RangeMax: 3.5`（[`config/static/rtabmap.yaml`](../../config/static/rtabmap.yaml)）对小场地足够，不用改。

---

## 7. 原先写死在代码里、现已移进 `config.yaml` 的参数

下面这些原来是代码里的字面量，现在都放进了 [`blind/config.yaml`](../../blind/config.yaml)，默认值与原来相同，SIM 行为不变。

| 配置项 | 默认值 | 作用 | REAL 为什么可能要改 |
|---|---|---|---|
| `coverage.pocket_min_area` | 0.15 m² | 比它小的口袋直接丢掉 | 半尺寸场地里最小房间的口袋可能 < 0.15 m²，会被**直接丢掉**，Room look 永远看不到它（起点 0.04） |
| `coverage.blacklist_radius` | 0.35 m | 失败站位周围多大范围不再选 | 场地缩小后，一次失败就拉黑一大片（起点 0.20） |
| `coverage.min_range` | 0.25 m | 比这更近的墙不算“看过” | 一般不用改 |
| `vision.sighted_max_distance` / `sighted_max_view_deg` | 4.0 m / 75° | 多近、多正算“看清了”（触发确认、打断导航） | 应和 C3/C4 实测值一致 |
| `vision.estimate_max_distance` / `estimate_max_view_deg` | 3.5 m / 60° | 哪些观测参与牌子位置、朝向的估计 | 同上，通常略严于上一行 |
| `vision.wall_facing_agree_deg` | 35° | 墙面法向与 PnP 朝向相差多少以内，才用墙面法向 | 一般不用改 |
| `room.near_wall_t` | 0.30 m | 离牌子这么近仍算后墙，门框线不会出现在这里 | 房间很浅时可降到 0.20 |
| `room.door_sustain` | 0.10 m | 一侧要连续打开这么长才算门框线 | 地图噪声大时加大到 0.15 |
| `room.width_jump` / `room.back_window` | 0.40 m / [0.2, 0.7] m | 回退判定：宽度比后墙处宽多少算出门；后墙宽度在哪一段测 | 房间深度只有约 0.85 m 时，[0.2, 0.7] 太靠前，改成约 [0.1, 0.4]、跳变 0.25 |
| `room.view_min_distance` / `view_max_distance` | 0.8 / 3.0 m | 门口位姿离牌子的距离范围 | 小场地可降到 0.6 |
| `room.view_max_lateral` | 0.30 m | 门口位姿偏离房间轴线的范围 | 门只有约 0.5 m 宽时降到 0.15 |
| `room.park_max_lateral` | 0.40 m | 停车位偏离轴线的范围 | 房间宽约 0.5 m 时降到 0.15 |
| `room.park_min_from_view` | 0.30 m | 停车位离门口位姿至少多远 | 一般不用改 |
| `park.lidar_half_width_deg` | 3° | PARK 时沿相机方向取 LiDAR 距离的角度窗 | 牌子处 LiDAR 缺点严重（D2）时放宽到 5° |
| `park.lidar_agree_m` | 0.30 m | 相机与 LiDAR 距离相差多少以内用 LiDAR | 见 §5.4 |
| `recovery.wall_clearance` | 0.30 m | 脱困时退到离最近障碍多远 | 窄房间里可能永远达不到，降到 0.22–0.25 |
| `recovery.touch_distance` | 0.22 m | 比这更近算“贴墙” | 应略大于机器人中心到外壳的距离 |
| `recovery.backup_m` | 0.15 m | Nav2 BackUp 后退距离 | 一般不用改 |

仍留在代码里的只有超时、脱困时的内部速度这类与场地尺寸无关的实现细节。

---

## 8. 推荐的上车流程

1. **测量**：按 §1 填好记录表。B1、C1–C4、A1–A3 最重要。
2. **改参数**：先改 P0（§2），再按测量值改 §3、§4（Nav2）、§5。改过的值和原因写进提交说明，方便回退。
3. **只开相机**：`make decode` + `make check`。在门口、走廊几个典型位置确认能读到每块牌子。顺便做 C5：比对 PnP 距离和卷尺距离，误差 > 5% 时先回头查 B1 和内参。
4. **建一张图**：`make mapping`，teleop 慢速跑一圈，在 RViz 里检查门宽和墙是否完整（D4）。
5. **只开导航**：`make nav`，按 §4.4 检查代价地图，发几个单点目标（穿过最窄的门、进出最小的房间），确认到点误差和转身都正常。
6. **第一次自主运行**：`USE_SIM_TIME=false make blind`，同时开 RViz 看 `/<robot>/blind/debug` 标记（门口、停车位、目标点）。全程有人看着，随时准备按停。
7. **看结果文件** `blind/results/blind_*.json`：
   - `stops[].tier`：全是 `safety-net/...` 说明房间没被切出来，回去查 `pocket_opening_radius`、`room_min_area`、`pocket_min_area`。
   - `entrances.*.door_from_sign_m`：应接近实测的房间深度。偏很多说明牌子位置偏了（查 B1、内参），或者 `side_cap` 不合适。
   - `park.sensor_check`：`lidar_range_m` 和 `camera_range_m` 的差，直接反映 PnP 的距离偏差。
8. **一次只改一类参数**，再跑。
