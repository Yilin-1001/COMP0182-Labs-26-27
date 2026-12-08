# Level 3：代码结构和函数调用

先看文件和线程，再从入口函数开始，一张图展开一个函数。框的标题是代码里的调用；左上角灰色小字是函数所在文件（不写就是 `blind_search.py`）；虚线浅灰面板列出某个函数内部依次调用的子函数；粗边框表示在另一张图里展开。

建议的阅读顺序：`main_run` → `calls_explore` → `calls_confirm` → `calls_park`，开车细节看 `calls_move_to_view` / `calls_go` / `calls_recover`，后台看图看 `calls_on_image`。

## 文件

![modules](modules/modules.png)

主程序是 [`blind_search.py`](../../blind_search.py)，其余文件都是不依赖 ROS 的纯计算模块（离线测试 `make blind-test` 直接测试它们）：
[`coverage.py`](../../coverage.py) 决定去哪看，[`room_geometry.py`](../../room_geometry.py) 算门线、入口和停车位姿，[`vision.py`](../../vision.py) 负责识别和定位牌子，[`grid.py`](../../grid.py) 提供栅格地图上的基本运算。

## 线程和共享数据

![threads](threads/threads.png)

- ROS 回调在执行器线程里运行，只负责写入最新数据（左列 → 中列）。
- 任务本身（`run()` 中的两个阶段）在主线程里按顺序执行，只通过右列这几个函数读取数据（虚线）。
- 读写共用一把锁 `self.lock`；规划时用 `snapshot()` 取一份副本，算的过程中不会被新地图打断。

## 入口：`main()` 和 `run()`

![main_run](main_run/main_run.png)

- `run()` 里任何一步抛出 `MissionError`、TF 错误或按下 Ctrl-C，都会走右侧虚线：`stop_robot()`。
- 无论成功还是失败，`finally` 里都会调用 `save_result()` 写结果文件。

## `phase_explore()`

![calls_explore](calls_explore/calls_explore.png)

- 每一轮自上而下做第一个成立的分支：`pending_id()` → `next_room_look()` → `next_view()`。
- "开车途中看到牌子就停下"是这样实现的：`move_to_view()` 收到 `interrupt=pending_id`，`navigate()` 每 0.1 s 调用一次 `pending_id()`，一旦返回某个牌子就取消导航，返回 `"interrupted"`。

## `confirm_entrance()`

![calls_confirm](calls_confirm/calls_confirm.png)

- `entrance_plan()` 依次调用右侧面板里的三个函数：牌子位置和朝向 → 门线 → 入口位姿。
- 开不到或读不到，就把这个位姿加入 `failed`，换一个位姿再来一趟，最多 3 趟。

## `phase_park()`

![calls_park](calls_park/calls_park.png)

- 右侧竖线上的每一个出口都是 `raise MissionError`：PARK 只要有一步不确定就停，不会猜。
- 相机给方向，LiDAR 给距离；两者相差超过 0.3 m（或没有 LiDAR 读数）时只用相机位置（橙色）。

## 开车：`move_to_view()` 和 `go()`

![calls_move_to_view](calls_move_to_view/calls_move_to_view.png)

- `move_to_view()`（EXPLORE、确认入口）返回结果字符串，由调用者决定下一步。左侧面板列出 `navigate()` 可能返回的每一种结果。
- 离目标不到 0.15 m 时不导航，只原地转到目标朝向。

![calls_go](calls_go/calls_go.png)

- `go()` 只被 PARK 使用，比 `move_to_view()` 严格：重试后仍失败，或者到达后位姿验证不过（0.25 m、0.35 rad），都直接抛出 `MissionError`。

## 恢复：`recover()`

![calls_recover](calls_recover/calls_recover.png)

- 两种开车方式失败后都先调用 `recover()`，再重试一次。
- 已经贴墙时 Nav2 的后退和旋转会拒绝执行，所以直接用 `cmd_vel` 脱困（`escape_from_wall()`，橙色）。

## 每一帧图像：`on_image()`

![calls_on_image](calls_on_image/calls_on_image.png)

- 每一帧都会记入 `frames`（"连续 3 帧读到"用它），即使 TF 查不到。
- 只有 TF 可用时才计算牌子在地图中的位置（`tracks`），并且只有转得够慢时才把相机看到的墙记为已看过（`coverage`）。
