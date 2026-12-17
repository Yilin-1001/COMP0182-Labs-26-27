# 实验室展示操作指南（真机）

所有命令都在**仓库根目录** `COMP0182-Labs-26-27/` 下运行，用 Bash 终端。

| 想做什么 | 看哪里 |
|---|---|
| 换机器人编号、IP、域 | [第 1 节](#1-选择机器人) |
| 每次上场前的检查 | [第 2 节](#2-启动网络两个挑战通用) |
| 跑 Challenge 1 | [第 3 节](#3-challenge-1单车盲搜并停车) |
| 跑 Challenge 2 | [第 4 节](#4-challenge-2双车或三车换位) |
| 两个挑战之间切换 | [第 5 节](#5-从一个挑战切换到另一个) |
| 出问题了 | [第 6 节](#6-常见问题) |
| 真机不能用 | [第 7 节](#7-备用方案仿真) |

> **紧急停止**
> - Challenge 1：在运行 `make -C 7 blind` 的终端按 **Ctrl+C**。
> - Challenge 2：在运行 `./8/run_real_dqn.sh` 的终端按 **Ctrl+C**，所有车一起停。
> - 如果车没停，直接拿起机器人或关掉它的电源。展示时手边要有人负责这件事。

---

## 1. 选择机器人

**只需要改一个文件：`network/.env`。** 用 `source network/env_zenoh.sh` 之后，`7/.env` 和 `8/.env` 都不会被读取，不用改它们。

| 变量 | 含义 | 规则 |
|---|---|---|
| `REAL_DOMAIN` | ROS 域编号 | 必须和**每一台**机器人上设置的域相同 |
| `REAL_ROBOTS` | 机器人名字，空格隔开 | 顺序就是 A、B、C。Challenge 1 只用第一个 |
| `ZENOH_TARGETS` | 机器人 IP，逗号隔开，**不加引号和空格** | 数量和顺序与 `REAL_ROBOTS` 一致 |

其他变量保持不变（`ZENOH_PORT=7447`，`REAL_MAP=custom`）。

### 直接复制的配置

先备份一次：

```bash
cp network/.env network/.env.backup_demo
```

然后按需要运行其中一条：

```bash
# Challenge 1：单车 tb_111
sed -i 's/^REAL_DOMAIN=.*/REAL_DOMAIN=111/; s/^REAL_ROBOTS=.*/REAL_ROBOTS="tb_111"/; s/^ZENOH_TARGETS=.*/ZENOH_TARGETS=192.168.0.111/' network/.env

# Challenge 2 双车：A=tb_111，B=tb_116（与演示视频相同）
sed -i 's/^REAL_DOMAIN=.*/REAL_DOMAIN=111/; s/^REAL_ROBOTS=.*/REAL_ROBOTS="tb_111 tb_116"/; s/^ZENOH_TARGETS=.*/ZENOH_TARGETS=192.168.0.111,192.168.0.116/' network/.env

# Challenge 2 三车：A=tb_111，B=tb_112，C=tb_116（与演示视频相同）
sed -i 's/^REAL_DOMAIN=.*/REAL_DOMAIN=111/; s/^REAL_ROBOTS=.*/REAL_ROBOTS="tb_111 tb_112 tb_116"/; s/^ZENOH_TARGETS=.*/ZENOH_TARGETS=192.168.0.111,192.168.0.112,192.168.0.116/' network/.env
```

检查结果：

```bash
grep -E '^(REAL_|ZENOH_)' network/.env
```

**换成别的机器人**：把命令里的编号和 IP 换掉即可。实验室的 IP 通常是 `192.168.0.<编号>`，例如 `tb_123` 对应 `192.168.0.123`，以老师给的为准。

### 改完之后必须做

1. 关掉路由器终端和所有正在运行的命令（Ctrl+C）。
2. 重新启动路由器。
3. 在**每个**终端重新运行 `source network/env_zenoh.sh`。旧终端不会自动更新。

### 机器人那一侧

树莓派上的名字和域由老师管理，在 `~/turtlebot3/.env` 里。请老师确认：

- 名字是 `tb_<编号>`，不是默认的 `tb_NO_NAME`。
- Challenge 2 的所有车都在**同一个域**（上面的配置是 111）。例如 `tb_116` 也要设成 111，不是 116。
- 驱动已启动，并且用的是 Zenoh（在 `~/turtlebot3` 里运行 `make tb-humble`，保持终端打开）。

### 换车对相机的影响（只影响 Challenge 1）

目前只有 **`tb_111`** 的相机标定过，Challenge 1 请优先用它。

如果只能换车，在 `7/config/camera_intrinsics_real.yaml` 的 `sim: *tb_111` 下面加一行，临时借用 `tb_111` 的参数：

```yaml
tb_116: *tb_111
```

这是近似值：标志位置和停车会差一些，上场前先试跑一次。不加这一行，程序会退回到未标定的默认设置。

---

## 2. 启动网络（两个挑战通用）

笔记本先连上实验室的机器人 Wi-Fi。

**终端 1：路由器，全程保持打开**

```bash
./network/start_router.sh
```

**终端 2：检查**

```bash
source network/env_zenoh.sh
./network/check_network.sh
```

每台车都应显示 `router 192.168.0.xxx:7447 reachable`。接着检查传感器：

```bash
make -C 7 check-hardware     # Challenge 1
make -C 8 check-hardware     # Challenge 2，检查所有车
```

每台车都应显示 `Ready: /tb_xxx/scan, /tb_xxx/odom, TF and Twist.`。没有看到 `Ready` 就不要往下走，先看[第 6 节](#6-常见问题)。

---

## 3. Challenge 1：单车盲搜并停车

### 3.1 设置目标水果

老师公布目标后，改 `7/config/real_mission.yaml` 第 2 行：

```bash
sed -i 's/^target_fruit:.*/target_fruit: apple/' 7/config/real_mission.yaml
grep -A4 -E '^(target_fruit|marker_id_to_fruit)' 7/config/real_mission.yaml
```

可选 `banana`（ID 7）、`apple`（ID 23）、`strawberry`（ID 42）。

- 如果老师换了 ID 和水果的对应关系，改同一文件里的 `marker_id_to_fruit`。
- 如果标志尺寸变了，改 `black_square_m`，它是**黑色方块的边长**，现在是 0.11 m（12 月 17 日展示场地）。改完要重启 `decode` 和 `blind`。

### 3.2 摆放

- 机器人可以放在场内任意位置，朝向不限，离墙留出转身空间。
- 三个标志的位置不用告诉程序。
- **不需要**在 RViz 里设置初始位置，地图是边走边建的。

### 3.3 启动

每个终端先运行 `source network/env_zenoh.sh`，然后按顺序启动：

| 终端 | 命令 | 看到什么再继续 |
|---|---|---|
| 3 | `make -C 7 mapping` | 持续打印 `rtabmap (n): Rate=...` |
| 4 | `make -C 7 decode` | `Using tb_111 calibrated K and D` |
| 5 | `make -C 7 nav` | `Managed nodes are active` |
| 6 | `make -C 7 rviz` | 能看到地图和激光点 |
| 7 | `make -C 7 blind` | **车会立刻开始动** |

> 运行终端 7 之前：人离开场地，确认急停的人就位。`blind` 没有二次确认。

### 3.4 正常过程

1. 原地分步转一圈扫描。`tb_111` 是 15 步，约 35 秒。
2. 找门、看标志。确认一个就打印 `ENTRANCE <水果> confirmed`。
3. 三个都确认后去目标房间，打印 `PARK: ...`。
4. 结束时打印 **`MISSION COMPLETE: parked in room_x`**。

之前两次拍摄的用时是 4 分 36 秒和 7 分 12 秒。复杂布局会更久，中途停下来看墙是正常的。

结果存在 `7/blind/results/blind_<时间>.json`。

### 3.5 重跑一次

1. 在终端 7、5、3 依次按 Ctrl+C。
2. 把车放回起点。
3. 重新启动 `mapping` → `nav` → `blind`。`decode` 和 `rviz` 可以不关。

必须重启 `mapping`，否则新的一次会沿用旧地图。

---

## 4. Challenge 2：双车或三车换位

运行前关掉 Challenge 1 的所有程序。这里会自动启动定位、导航和 RViz，**不要**再手动启动 `mapping` 或 `nav`。

换位规则：双车互换；三车是 A→B 的位置，B→C 的位置，C→A 的位置。

### 4.1 摆放

下面是演示视频用过的位置。站在前墙外、面向场内看：x 向右，y 向前。L 形墙在左前方的房间里。

**双车**

| 车 | 地图坐标 (m) | 用尺子量 |
|---|---|---|
| A | (1.555, 0.645) | 前侧中间通道，离前墙内侧 46 cm |
| B | (1.555, 2.145) | 后侧中间通道，离后墙内侧 62 cm |

**三车**

| 车 | 地图坐标 (m) | 用尺子量 |
|---|---|---|
| A | (1.555, 0.645) | 前侧中间通道，离前墙内侧 46 cm |
| B | (1.555, 2.295) | 后侧中间通道，离后墙内侧 46 cm |
| C | (2.755, 1.545) | 走廊右端，离右墙内侧 24 cm，离后墙内侧 122 cm |

- 位置要在 **6 cm 以内**，朝向不限。量的是机器人的旋转中心，不是外壳边缘。
- 两条中间通道宽约 48 cm，车大致放在通道中线即可（比正中偏左 3 cm）。

也可以用别的位置，但必须落在网格点上：`x = -0.32 + (i + 0.5) × 0.15`，`y = -0.33 + (j + 0.5) × 0.15`。程序会先预测，预测失败就不会让车动。

### 4.2 启动

终端 1 的路由器保持打开。**终端 2：**

```bash
source network/env_zenoh.sh
make -C 8 check-hardware
./8/run_real_dqn.sh
```

双车还是三车由 `REAL_ROBOTS` 里的数量决定，命令不变。

### 4.3 设置初始位置

RViz 打开后：

1. 点 **2D Pose Estimate**，在 **A** 车的位置按下，朝车头方向拖动，松开。
2. 同样依次设置 **B**，三车再设置 **C**。顺序不能错。
3. 看激光点是否和墙重合。某台没对准，就在终端输入它的字母（例如 `B`）并回车，再重新拖一次。

### 4.4 开始

1. 等终端出现 **`READY. Verify all poses, scans, paths and clear arena. ...`**。
2. 检查 RViz 里的预测路线，确认场地没有人和杂物。
3. 输入 **`GO`** 并回车。只按回车不会启动。

车速上限是 0.06 m/s，看起来慢是正常的。

| | 准备（启动到 GO） | 换位 |
|---|---|---|
| 双车（视频那次） | 约 6 分钟 | 3 分 13 秒 |
| 三车（视频那次） | 约 9 分钟 | 2 分 43 秒 |

**准备时间比运行时间长**，请提前开始。

结果、轨迹和 RViz 录像自动存在 `8/recordings/swap2_<时间>/` 或 `swap3_<时间>/`。RViz 窗口不要关闭、遮挡或缩放，否则会影响录像。三车那次的 RViz 录像在车开始动之前就停了，所以请同时用手机拍。

### 4.5 重跑一次

把车放回起点，再运行 `./8/run_real_dqn.sh`，重新设置初始位置。路由器不用重启。

### 4.6 只演练、不动车

```bash
make -C 8 localise
```

可以练习设置初始位置和查看预测路线，不会发送运动指令。它默认预览 CBS 的路线，不是 DQN 的。

---

## 5. 从一个挑战切换到另一个

1. 在所有终端按 Ctrl+C，包括路由器。
2. 运行[第 1 节](#1-选择机器人)中对应的 `sed` 命令。
3. 重新启动路由器：`./network/start_router.sh`。
4. 每个终端重新 `source network/env_zenoh.sh`。
5. 运行 `./network/check_network.sh`，再进入第 3 或第 4 节。

确认没有遗留程序（没有输出就是干净的）：

```bash
pgrep -af 'rtabmap|controller_server|amcl|rmw_zenohd'
```

---

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `Local router unavailable` | 终端 1 的路由器没开，运行 `./network/start_router.sh` |
| `tb_xxx: router ... unreachable` | `ping` 这台车的 IP。不通：检查 Wi-Fi、电源和 IP。通：车上的驱动没启动，找老师 |
| 网络通，但 `check-hardware` 没有 `Ready` | 多半是域或名字不一致。对照 `network/.env` 和车上的设置 |
| 改了 `network/.env` 却没变化 | 路由器没重启，或者终端没有重新 `source` |
| `Robot names and order must match REAL_ROBOTS` | 同上，重新 `source network/env_zenoh.sh` |
| **C1** 一直 `Waiting for map, costmap, TF, camera and Nav2` | 看 `mapping`、`decode`、`nav` 哪个终端报错，重启那一个 |
| **C1** 经过标志却没识别 | 看 `decode` 终端是否还有输出；检查光线和反光，以及 `black_square_m` |
| **C1** `MISSION STOPPED: ...` | 车已停下。记下原因，按 3.5 重跑 |
| **C2** `high AMCL uncertainty` | 最常见，准备时间主要花在这里。先等十几秒，数值通常会慢慢降到 5 cm 以下。不再下降就输入字母，重新拖一次，位置和方向要更准 |
| **C2** `outside a valid start` | 车离网格点超过 6 cm。先检查激光是否对齐，再挪车 |
| **C2** `Not confirmed` | 还没出现 `READY` 就输入了内容，等 `READY` 再输入 `GO` |
| **C2** `DQN prediction failed. No motion.` | 这组起点策略解不了，换成 4.1 的位置 |
| **C2** `Already controlled: ...` | 还有别的程序在控制车，通常是 Challenge 1 的 `nav` 没关 |
| **C2** `Existing publisher on /map` | 还有旧的定位或建图程序，用第 5 节的 `pgrep` 查 |
| **C2** 中途 `Stopping all robots: Unexpected publisher count on /tb_xxx/odom` | 那台车的连接断了或驱动重复启动。重新跑 `check-hardware`，确认后重跑。12 月 15 日遇到过一次 |

---

## 7. 备用方案：仿真

真机不能用时，在**新终端**里运行，不需要路由器和机器人。不要在已经 `source env_zenoh.sh` 的终端里运行。

**Challenge 2（一条命令）**

```bash
source network/env_sim.sh
source 8/ros2_ws/install/setup.bash
cd 8
python3 -m marl_swap.gazebo_run --domain 42 --method dqn --gui \
  --scenario marl_swap/data/scenario_swap2.json --out-dir results/challenge2/demo_$(date +%H%M%S)
```

**Challenge 1**：每个终端先 `source network/env_sim.sh`，再依次运行：

```bash
make -C 7 sim START=random MARKERS=random
make -C 7 mapping
make -C 7 decode
make -C 7 nav
make -C 7 rviz
make -C 7 blind
```

仿真的目标水果在 `7/config/sim_mission.yaml` 里，和真机的是两个文件。

也可以直接播放 `Support Material/Videos/` 里的四个演示视频。

---

## 8. 上场前清单

- [ ] 笔记本充满电，连上机器人 Wi-Fi
- [ ] 老师确认了机器人编号、IP、域，并启动了驱动
- [ ] `network/.env` 已改，路由器已重启
- [ ] `check_network.sh` 全部 `reachable`，`check-hardware` 全部 `Ready`
- [ ] Challenge 1：`target_fruit` 是老师公布的水果
- [ ] Challenge 2：车放在 4.1 的位置，误差在 6 cm 内
- [ ] 有人负责急停
- [ ] 备用视频能播放
