# Level 1：整体理解

## 任务 = EXPLORE + PARK

![mission](mission/mission.png)

- **EXPLORE**：没有预先给定的地图。机器人一边建图一边找三个牌子；看到一个牌子，就开到它所在房间的门口，在那里确认读到。输出是三个房间入口（水果 → 入口位姿，并编号为 room_1..3）。
- **PARK**：从三个入口中找出 `target_fruit` 所在的房间，回到它的门口再读一次牌子，然后开进去停好。
- 任何一步失败都会让机器人停下（`MISSION STOPPED`），不会猜。无论成功还是失败，都会写出结果文件。

两个阶段的内部流程见 [Level 2](../level2_phases/README.md)。

## 它依赖什么

![system](system/system.png)

- `make blind` 自己不建图，也不做路径规划：地图和坐标系来自 RTAB-Map（`make mapping`），开车交给 Nav2（`make nav`），图像来自解码器（`make decode`）。
- 它的输出是给 Nav2 的导航目标（只有在停车和贴墙脱困时才直接发 `cmd_vel`）、RViz 调试标记，以及 `blind/results/` 下的结果文件。
