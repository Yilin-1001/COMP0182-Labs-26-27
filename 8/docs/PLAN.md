# Challenge 2 实现计划（v0.2，已确认）

> 配套 [SPEC.md](SPEC.md) v1.5 使用。SPEC 规定"做成什么样"，本计划规定**实现顺序、模块接口和每一步的完成标准**。
> 第 0 步的接口一旦确认，后续步骤只按接口实现；若必须改接口，先改本文件再改代码。

---

## 1. 总体顺序

两条线并行推进，在第 6 步汇合：

```mermaid
flowchart LR
    S0["0 接口与类型"] --> S1["1 grid_builder"]
    S1 --> S2["2 validity + executor_core + adg"]
    S2 --> S3["3 env_2d + baselines"]
    S3 --> S4["4 benchmark 数据集与场景 H"]
    S4 --> S5["5 2D 基线冻结"]
    G["G Gazebo 改造<br/>(world / 3 车 / 双足迹 / 真值 / 限速)"] --> S6
    S5 --> S6["6 ros2_executor + CBS 跑通场景 H"]
    S6 --> S7["7 DQN 训练与三方对比"]
    S3 -.-> S7
```

- **2D 线（0 → 5）**：纯 Python，不依赖 ROS，全部可以离线单测。
- **Gazebo 线（G）**：只改 Lab 8 的启动与仿真资源，不依赖 2D 线，可以从第 0 步起同时开工。它的集成风险最大，越早暴露问题越好。
- **DQN（7）**：代码可以在第 3 步之后开始写，正式训练要等第 4 步的数据集冻结。

---

## 2. 通用约定

- **位置与运行方式**：新代码放在 `8/marl_swap/` 包内，从 `8/` 目录运行（`python3 -m marl_swap.<module>`），直接 `import exercises.*` 复用 Lab 8 代码，不修改 `exercises/`。
- **Python 环境**：虚拟环境 `~/.venvs/marl_swap`（以 `--system-site-packages` 创建，可直接使用 ROS 2 的 `rclpy` 和系统的 numpy、pytest），其中安装 GPU 版 PyTorch（CUDA 12.8 wheel，支持 RTX 5070 Ti）。DQN 训练与评测用 `~/.venvs/marl_swap/bin/python` 运行；其余模块用系统 `python3` 或该环境均可。
- **测试**：`8/marl_swap/tests/`，用 pytest：`python3 -m pytest marl_swap/tests -q`。另在 Makefile 加 `swap-test` 目标；原有 `make check` 不变，且每一步完成后都要确认它仍然通过。
- **单位与坐标**：几何计算一律用 `arena_grid` 坐标系下的**米**。格子用整数 `Cell = (i, j)`，与 Lab 8 的 `Cell` 类型相同。只有 ROS 接口层才转换到 `map` 坐标系。
- **数据与产物**：
  - 冻结数据（网格、测试集、验证集、场景 H）放 `8/marl_swap/data/`，**纳入 git**；
  - 运行输出（日志、检查点、图表）放 `8/results/challenge2/`，该目录已被 `.gitignore` 忽略，不提交。
- **确定性**：所有随机过程显式传入种子；同一输入必须得到同一输出，测试要覆盖这一点。
- **提交**：每完成一步、测试通过后提交一次，一个逻辑改动一个提交。

---

## 3. 第 0 步：接口与类型（先定下来）

### 3.1 基本类型（`marl_swap/model.py`；事件日志在 `marl_swap/eventlog.py`）

> 不命名为 `types.py`，以免在某些运行方式下遮蔽 Lab 8 代码所用的标准库 `types` 模块。

```python
Cell = tuple[int, int]                       # 与 exercises.supplied.grid.Cell 一致

class Action(Enum):                          # 顺序固定，平局打破也用这个顺序
    N = (0, 1); S = (0, -1); E = (1, 0); W = (-1, 0); WAIT = (0, 0)

@dataclass(frozen=True)
class Move:                                  # 一条已承诺的边（WAIT 时 source == target）
    source: Cell
    target: Cell

class Status(Enum):
    IDLE        # 在格心静止，可接受新动作
    IN_TRANSIT  # 正在执行已承诺的边
    DEFERRED    # 已获批准，但须等前车腾空才出发（同批排序或 ADG 依赖）
    PARKED      # 已到终点，且本回合不会再移动（仅用于 CBS 计划结束后）

@dataclass
class RobotState:
    name: str                                # "A" / "B" / "C"
    cell: Cell                               # 逻辑所在格：在途时为承诺边的起点，到达后更新
    goal: Cell
    status: Status
    committed: Move | None                   # IN_TRANSIT / DEFERRED 时非空
    progress: float                          # 承诺边上的投影比例，截断到 [0, 1]；IDLE 时为 0
    pose_xy: tuple[float, float]             # 当前位置（arena_grid 米），2D 中由仿真计算，ROS 中来自 TF
    pose_stamp: float                        # 位姿时间戳（秒；2D 中为 tick 序号）
    wait_steps: int                          # 连续 Wait 步数（观测用）

JointAction = dict[str, Action]              # 只含本次需要决策的空闲车；在途车的动作是强制动作
```

### 3.2 网格（`marl_swap/grid_builder.py` 的输出）

```python
@dataclass(frozen=True)
class ArenaGrid:
    meta: GridMeta            # map_sha256, map_yaml, tx, ty, theta, cell_m=0.15, r_wall=0.17, min_sep=0.34, shape
    cells: frozenset[Cell]    # V_main
    edges: frozenset[frozenset[Cell]]   # 通过连续净空校验的无向边
    rooms: dict[str, frozenset[Cell]]   # "B1".."F3" → 房间格集合
    doorways: dict[str, frozenset[Cell]]  # 门道格（只用于日志、绘图、延迟触发）

    def neighbours(self, c: Cell) -> list[Cell]          # 顺序：E, W, N, S（与 Lab 8 Grid 相同）
    def legal(self, c: Cell, a: Action) -> bool
    def dist(self, u: Cell, g: Cell) -> int              # 预计算最短路表；不可达抛异常
    def center(self, c: Cell) -> tuple[float, float]     # arena_grid 米
    def to_map(self, xy) -> tuple[float, float]          # (tx, ty, θ) 正变换
    def from_map(self, xy) -> tuple[float, float]        # 逆变换
    def to_lab8_costmap(self) -> Costmap                 # 0.15 m 分辨率；V_main 内代价 0，其余 254；供 Lab 8 CBS 使用
```

保存为 `marl_swap/data/grid_arena_real.json`（含 `dist` 表；138 × 138 规模很小）。加载时校验地图 SHA-256，不一致就报错。

### 3.3 几何（`marl_swap/geometry.py`）

```python
def point_segment_distance(p, a, b) -> float
def segment_segment_distance(a0, a1, b0, b1) -> float           # 静态最小距离（异步保守判据）
def sync_min_distance(a0, a1, b0, b1) -> float                 # 包装 exercises.supplied.paths.minimum_distance，换算成米
def segment_to_pixel_squares_distance(a, b, squares) -> float  # 斜向净空校验（grid_builder 用）
```

所有阈值比较统一使用 `>= threshold - 1e-10`。

### 3.4 名义合法性（`marl_swap/validity.py`，SPEC §4.1 / §4.4）

```python
def nominal_check(grid, cur: dict[str, Cell], nxt: dict[str, Cell]) -> Violation | None
    # 依次检查：静态净空、顶点冲突、边对换、同步连续净距；返回首个违规及原因，合法返回 None

def valid_joint_actions(grid, states: dict[str, RobotState]) -> list[dict[str, Action]]
    # 空闲车枚举 5 个动作，在途车/DEFERRED 车动作固定；
    # 保留"名义合法 + 对在途剩余扫掠段与静止车的静态距离 ≥ 0.34 m"的组合；
    # 结果按 Action 顺序确定性排序；全 WAIT 组合必然在内
```

### 3.5 统一异步执行器核心（`marl_swap/executor_core.py`，SPEC §4.2）

**与时间无关、与 ROS 无关**。2D 仿真器和 ROS 节点都只做三件事：喂位姿、提交请求、执行它给出的指令。

```python
class ExecutorCore:
    def __init__(self, grid: ArenaGrid, robots: dict[str, RobotState], log: EventLog)

    # 输入
    def update_pose(self, name, xy, stamp) -> None            # 更新位置与边上进度
    def submit(self, batch: dict[str, Move]) -> BatchResult    # 原子批准一批动作
        # 对批内每对动作做并行/排序分类；排序者设为 DEFERRED 并记录依赖（前车, 后车）；
        # 对在途剩余扫掠段与静止车再查一次；任何一项不过则整批拒绝并说明原因
    def mark_arrived(self, name) -> None                      # 到达已确认（2D：仿真到达；ROS：SUCCEEDED + TF ≤ 6 cm 且在格内）

    # 输出
    def releasable(self) -> list[str]                         # 依赖已满足的 DEFERRED 车：
        # 前车新鲜位姿 + 剩余承诺轨迹 与 后车整条候选边的可预见最近中心距 ≥ 0.34 m
    def start(self, name) -> Move                             # 把 DEFERRED/新批准的车置为 IN_TRANSIT，返回要下发的边
    def snapshot(self) -> dict[str, RobotState]

    # 监控
    def separation_status(self) -> list[PairDistance]         # 三对实测中心距，供违规/急停判定
```

辅助函数（单独测试）：

```python
def classify_pair(m1: Move, m2: Move) -> Literal["parallel", "first_then_second", "second_then_first"]
    # 前提是两者已通过同步校验；若出现"两种顺序都行"或"都不行"，抛异常（枚举已证明不会出现）
```

### 3.6 ADG（`marl_swap/adg.py`，SPEC §4.3）

```python
@dataclass(frozen=True)
class AdgNode:
    robot: str
    index: int            # 该车第几个移动动作（压缩掉 Wait）
    step: int             # 在 CBS 计划中的到达步 t
    move: Move

class Adg:
    @classmethod
    def from_paths(cls, grid, paths: dict[str, list[Cell]]) -> "Adg"   # Type-1 + 足迹跨车依赖 + 同步排序；有环抛 AdgCycle
    def ready(self, done: set[AdgNode]) -> list[AdgNode]               # 前驱都已完成的下一个动作
    def dispatchable(self, done, free: set[str]) -> list[AdgNode]      # 同上，但同步排序的前驱可同批出发
```

CBS 执行器每轮把 `dispatchable()` 的动作作为一批交给 `ExecutorCore.submit`：同一步内须排序的一对动作同批提交，由执行器在 tick 内按安全顺序执行（若等前车完成再派发，后车每次多等一个 tick，执行步数就会超过名义步数）。若 ADG 认为可以走、执行器却拦下，记为"ADG/执行器不一致"事件（视为 bug 指标，正常应为 0）。

### 3.7 方法接口（`marl_swap/baselines.py`、`marl_swap/dqn_vdn.py`）

```python
class OnlinePolicy(Protocol):              # 规则放行、DQN
    def decide(self, grid, states, valid: list[dict[str, Action]]) -> dict[str, Action]

class CbsPlanner:                          # 离线
    def plan(self, grid, starts, goals, max_expansions=10000) -> dict[str, list[Cell]] | Exhausted
```

- **CBS 封装**：调用 Lab 8 原版 `CBS`（高层不改），传入 `grid.to_lab8_costmap()`、`min_separation_m=0.34`。低层传一个包装函数：在 Lab 8 `space_time_a_star` 的基础上加入**边级封锁**。测试要求：在当前地图上（无封锁边），包装后的结果与原版逐字相同。
- **平局打破**：`tie_break_key(states, joint)` 放在 `validity.py`，规则放行与 DQN 共用（SPEC §5.3）。

### 3.8 场景与日志格式

**场景**（`marl_swap/data/*.json`，一个文件一个子集）：

```json
{"id": "S2-0042", "subset": "S2", "seed": 182,
 "starts": {"A": [i, j], "B": [i, j], "C": [i, j]},
 "goals":  {"A": [i, j], ...},
 "yaw_deg": {"A": 90, ...},
 "delays": [{"robot": "B", "trigger_step": 7, "delta_k": 5}],
 "witness": {"source": "cbs-200k", "makespan": 31} }
```

**日志**（每个回合一个 JSON，放 `results/challenge2/<run_id>/`）：

```json
{"meta": {"method": "cbs_adg", "scenario": "S2-0042", "variant": "delay",
          "map_sha256": "...", "spec_version": "1.5", "git_commit": "...",
          "footprints_loaded": {...}},
 "events": [{"t": 3.0, "type": "submit|defer|release|start|arrive|block|delay_on|delay_off|violation|estop|cm_intervention|adg_mismatch",
             "robot": "B", "data": {...}}],
 "metrics": {"success": true, "failure": null,
             "makespan_nominal": 31, "makespan_exec": 36, "soc_nominal": 80, "soc_exec": 91,
             "min_sep_m": 0.347, "min_wall_m": 0.19, "shield_interventions": 4, ...}}
```

指标字段按 SPEC §7.2 全部列出；2D 和 Gazebo 用同一结构，Gazebo 多出真值和 collision monitor 字段。

### 3.9 第 0 步完成标准
- 上述类型和函数签名以存根形式写入代码（函数体为 `raise NotImplementedError`），`import marl_swap` 成功；
- `pytest` 能跑（此时只有类型序列化往返测试）；
- 本节接口经你确认。

---

## 4. 2D 线：第 1–5 步

### 第 1 步：`grid_builder` + `geometry`
- **交付**：从 `arena_real.yaml/pgm` 构建 `ArenaGrid` 并保存 `grid_arena_real.json`；房间与门道格集合按 `arena_real.json` 墙体几何划分。
- **测试**：
  - 复现 SPEC §2.3：138 格、单一连通分量、205/205 边、最紧边 0.175 m、直径 31；`r_wall = 0.18` 时主连通区为 60 格；
  - 合成旋转地图单测：同一张地图旋转 θ 后，网格格数与边数不变；
  - 几何函数对照暴力采样（随机线段，误差 < 1e-9）。
- **完成标准**：以上测试全部通过，`make check` 仍通过。

### 第 2 步：`validity` + `executor_core` + `adg`
- **交付**：SPEC §4.1–§4.4 的完整实现。
- **测试**：
  - `classify_pair` 枚举测试：偏移 $[-4,4]^2$、4 邻域加等待、排除双车等待 → **1,232 并行 / 72 排序（两方向各 36）/ 0 歧义 / 0 不可行**；
  - `nominal_check` 与 Lab 8 `detect_conflict` 在随机路径对上结论一致；
  - 依赖释放：可预见最近距 0.33 m 时不释放，0.34 m 时释放；
  - 在途车剩余扫掠段的检查；全 WAIT 永远合法；
  - ADG：构造跟车、交叉、终点停驻的小例子，检查依赖边；人为构造环，检查 `AdgCycle`；
  - 46 步见证（旧版 96 格地图）：其路径通过 `nominal_check`，能构建无环 ADG。
- **完成标准**：以上测试通过。
- **结果（2026-12-09）**：`make swap-test` 63 项通过。另加两项性质测试：① 随机异步执行：从 `valid_joint_actions` 随机选联合动作，以随机速度和停滞执行，执行器从不拒绝、实测中心距始终 ≥ 0.34 m，且确实出现了须排序的动作对；② 46 步见证和走廊/交叉小例子按 ADG 异步派发，无 ADG/执行器不一致、无违规。把释放条件或 ADG 跨车依赖去掉后，这些测试会失败。旧版地图在 `tests/fixtures/legacy_arena_real_2bfdb6a/`（取自提交 2bfdb6a，pgm 哈希与见证文件一致）。`validity` 增加 `pad_paths` / `plan_violation`，用于整条计划的名义校验（到达终点的车按停驻处理）。

### 第 3 步：`env_2d` + `baselines`
- **交付**：
  - `env_2d`：固定 tick 的 3 车环境，内部调用 `ExecutorCore`。无延迟时动作在 1 个 tick 内完成；同批排序的后车，若前车同 tick 完成，后车也在同一 tick 内完成（名义步数 = 执行步数）；前车被延迟时，后车一直等到依赖释放。延迟车停在触发进度处，额外占用 $\Delta k$ 个 tick。
  - 无进展失败、超时截断、失败分类、事件日志（§3.8 格式）。
  - `baselines`：CBS 封装 + ADG 执行；最短路规则放行。
- **测试**：
  - 固定动作请求驱动的"A 减速 / B 被拦 / C 推进"测试；
  - CBS 在若干小场景上的 SoC 与 Lab 8 原版直接调用一致；
  - 无延迟时 CBS + ADG 的执行步数等于名义步数；
  - 规则放行在一个已知的对称僵持例子上触发无进展失败（证明该指标确实可用）。
- **完成标准**：以上测试通过；能对单个场景输出完整日志。
- **结果（2026-12-10）**：`make swap-test` 86 项通过（本步新增 23 项）。`python3 -m marl_swap.runner --scenario <json> --method cbs_adg|rule --out <log>` 输出单回合完整日志（meta 含方法、场景、变体、地图哈希、SPEC 版本、git 提交）。三个 3 车互换小场景上：CBS + ADG 无延迟时执行步数等于名义步数（makespan 24/11/22），A 在第 3 步延迟 5 个 tick 后 makespan 增加 1–5，均无违规；规则放行三例都在 1 格宽走廊里两车来回让行（活锁），因为每步都有换格、不算无进展，最终超时截断；完全对称的走廊对顶例子则触发无进展失败。CBS 在 `arena_real` 网格上的耗时差异很大（`1 ms`–`4.8 s`），不少随机 3 车互换在 1 万次扩展内耗尽，第 4 步生成测试集时需要单独统计。

### 第 4 步：`benchmark`（数据集与场景 H）
- **交付**：
  - S1/S2/S3 各 100 组 + 验证集各 50 组，含无延迟与延迟版本、出生朝向，写入 `marl_swap/data/`；
  - 可解见证：先用三种基线中已有的合法排程作见证，其余用 200k 扩展 CBS 求解，仍无见证的标为"未知"；
  - 场景 H 自动搜索：枚举 B1/F1/B3/F3 内的起终格、朝向、A 的门道触发边与触发进度，只接受满足 SPEC §3.3 两条预验证条件的组合，保存参考轨迹后冻结；
  - 训练采样器：按 SPEC §5.5 的分布采样，按哈希排除测试集、验证集和 H。
- **测试**：同一种子生成结果逐字节相同；测试集、验证集、训练采样三者无重叠；所有样本起点两两间距 ≥ 0.34 m；H 的预验证条件在冻结数据上再验证一次。
- **完成标准**：数据文件提交；"未知"样本数量在日志中给出。
- **结果（2026-12-10）**：`python3 -m marl_swap.benchmark generate` / `search-h`，数据在 `marl_swap/data/`（`test_S1-3.json`、`val_S1-3.json`、`scenario_h.json`），任务按"去掉车名的 (起点, 终点) 对"哈希去重和排除。
  - 见证来源（测试集 S1 / S2 / S3）：基线 CBS 40 / 37 / 87，规则放行 9 / 26 / 6，优先级规划 37 / 31 / 7，200k CBS 1 / 0 / 0，**未知 13 / 6 / 0**；验证集未知 8 / 3 / 0，合计未知 30 / 450。未知样本多为两车须经 1 格宽门道或死胡同房间互换。基线 CBS（1 万次扩展）在测试集上耗尽 60 / 63 / 13 组，第 5 步的 CBS 成功率上限由此决定。
  - 场景 H：200 个候选中 12 个通过 2D 预验证与连续时间检查。冻结组合：A (6,18)→(5,5)，B (8,6)→(8,17)，C (20,18)→(19,5)，朝向 270° / 90° / 180°；A 在 F1 门道边 (8,10)→(8,9) 进度 0.1 处延迟 $\Delta k = 8$。2D 参考中 B 的 (9,12)→(8,12) 在窗口内被拦 7 次，C 走完 7 条边；连续时间最坏一次 B 被拦 2 次、C 走 8 条边。几何上 A 只在这条边的前 26.7% 挡住 B，余量不大，Gazebo 三次重复会检验这一点。
  - `DelayEvent` 增加 `edge`（只在该边触发），场景 JSON 的延迟项多一个 `"edge": [[i, j], [i, j]]`（其余为 `null`）。

### 第 5 步：2D 基线冻结
- **交付**：CBS + ADG 与规则放行在全部测试集（无延迟 + 延迟）上运行；生成汇总表（SPEC §7.2 / §7.3）。
- **完成标准**：名义合法性冲突为 0；汇总 JSON 存档；记下基线代码的 git 提交号作为"冻结点"。之后对网格、合法性、执行器的任何修改都必须重跑基线。
- **结果（2026-12-10）**：`python3 -m marl_swap.evaluate --run baseline_2d --methods cbs_adg rule`，汇总存于 `docs/baseline_2d_summary.json`，逐回合日志在 `results/challenge2/baseline_2d/`（不入库）。**冻结点：提交 `1026092`。**

  | 测试集 | CBS + ADG 安全成功（无延迟 / 延迟） | 规则放行安全成功（无延迟 / 延迟） | CBS 失败 | 规则放行失败（延迟版） |
  |---|---|---|---|---|
  | S1 | 40 / 40（95% CI 0.31–0.50） | 29 / 29 | 预算耗尽 60 | 超时 58、无进展 13 |
  | S2 | 37 / 37 | 54 / 50 | 预算耗尽 63 | 超时 31、无进展 19 |
  | S3 | 87 / 87 | 69 / 64 | 预算耗尽 13 | 超时 30、无进展 6 |

  - 名义合法性冲突 0（CBS 计划 100% 通过校验）；ADG/执行器不一致 0；两方法全程无净距违规，2D 最小中心距 `0.375 m`（延迟版）。
  - CBS 只因 1 万次扩展预算耗尽而失败，延迟不影响成功率（ADG 等待），只拉长执行步数（S3 makespan 22.8 → 28.0）。规则放行失败多为走廊/门道来回让行的活锁（超时）。
  - McNemar：S3 上 CBS 显著更好（p ≤ 0.0015），S2 上规则放行显著更好（p ≤ 0.035），S1 差异不显著（p = 0.061）。双方都成功的样本上 makespan 差异不显著；SoC 在无延迟版 CBS 略低（S1–S3 均 p < 0.005），延迟版 S3 上 CBS 高 1.6 步（p = 0.002）。
  - CBS 平均规划耗时 4.1–13.2 s（主要花在耗尽预算的样本上）；规则放行单步决策约 0.5 ms，p99 约 2 ms。
  - 修复：首轮评测中 S1 的 CBS 成功率为 0，原因是 runner 没有给"计划中不动的车"停驻（ADG 中没有它的节点），已修复并加回归测试。

---

## 5. Gazebo 线：第 G 步（与 0–5 并行）

| 子步 | 内容 | 验证 |
|---|---|---|
| G1 | `navigation.launch.py` 增加 `world_file` 参数（默认仍为 `worlds/arena.world`）；Makefile 增加 `ARENA=real` 快捷方式（同时选定 Lab 7 的 `arena_real.world`、`arena_real.yaml` 和 `config/three_robots_real.yaml`）。Lab 8 已有的 `robots_file` 机制本身支持任意台数，`sim_inputs.NAMES` 只服务于 Task 1 演示和 `dispatch.py`，无需改动 | `make sim ARENA=real` 时 3 台车在 `arena_real.world` 中出生；默认参数下 Lab 8 Task 1 不受影响 |
| G2 | `ARENA=real` 时 3 车 AMCL 定位就绪（定位地图见 G3 结果） | 三车出生位姿与 AMCL 位姿一致 |
| G3 | 双足迹移植（SPEC §6.2）：`nav.launch.py` 支持选择调参文件和非对称轮廓；`nav2.yaml` 中全局代价图改用 `planner_footprint` | `python3 -m marl_swap.ros_tools footprints` 读出三车实际加载的足迹与到点容差，与 SPEC §2.4 一致；`ros_tools drive` 单车逐边穿过 B1–F1 门道往返无中止 |
| G4 | `sim_assets.prepare_robot` 为每台车加 p3d 真值插件（里程计源保持编码器） | `/<robot>/ground_truth` 话题有数据，与 Gazebo 中的模型位姿一致 |
| G5 | 限速注入：向 `/<robot>/speed_limit` 发 20% 限速并恢复 | 实测速度降到约 20%，恢复后回到正常 |
| G6 | 单车在最紧门道边上原地转向并通过；双车依次通过；测横向跟踪误差、AMCL 误差和 $T_{\text{step}}$ | 无"collision ahead"中止；数据写入标定报告 |

**G3 结果（2026-12-09）**：
- 三车足迹检查无问题（collision monitor 多边形发布在 odom 系，按刚体变换比较形状）。
- 用 Lab 7 的 `5 cm` 地图时，A 停在 (8,6) 后原地掉头被 RPP 判"collision ahead"中止：AMCL 与 Gazebo 真值差约 `6 cm`，车又停在目标前约 `7 cm`。改为 `1 cm` 定位地图（`marl_swap/loc_map.py` → `maps/arena_real_1cm.yaml`）和到点容差 `0.03 m`（`config/nav_tuning_swap.yaml`）后，A 在 (6,18)↔(8,6) 往返 28 条边全部成功，单边 `4.2–11.9 s`，到点误差 ≤ `3.7 cm`，终点 AMCL 与真值差约 `2 cm`。
- 三车 Nav2 同时启动时偶发生命周期服务应答丢失（某车卡在 Configuring/Activating）。`navigation.launch.py` 增加 `robot_stagger_s`（默认 0），`ARENA=real` 时 `STAGGER=8`，三车依次启动。

**G4–G6 结果（2026-12-10）**：
- G4：`scripts/sim_assets.py` 为每台车加 p3d 插件（`30 Hz`、无噪声，`/<robot>/ground_truth`），三车真值与 `gz model -p` 一致；`make check` 中新增插件测试。
- G5：`ros_tools drive --speed-limit 20` 下 A 跑 6 条边，峰值 `0.030 m/s`（不限速时 `0.15 m/s`），结束时发 `0` 恢复。此前所有边都只以 `0.03 m/s` 行驶，原因是 RPP 的 `approach_velocity_scaling_dist` 默认 `0.6 m`，整条 15 cm 路径都在减速区内；调为 `0.05 m`。
- G6：门道内原地转向先后出现三种中止：① RPP 前向碰撞检查在 `2.5 cm` 局部代价图上误判；② 默认 45° 以下边走边转，车偏出约 `3 cm`；③ 原地掉头 180° 约 `10 s`，超过进度检查的 `10 s`。对应调参见 SPEC §6.2（`nav_tuning_swap.yaml`，新键在 `nav.launch.py` 中有默认值，Lab 8 默认行为不变）。AMCL 观测模型调参（`sigma_hit 0.05` 等）实测比默认差（终点误差中位数 `2.8–5.3 cm` 对 `2.0–3.4 cm`），保持默认，`AMCL_PARAMS` 入口保留给实机。
- 最终标定：三车同时各跑一条路线，70 条边全部成功（含 30 条最紧边）；A、C 先后通过同一段最紧走廊，31 条边全部成功。$T_{\text{step}} = 4.3\ \text{s}$，误差数据见 SPEC §6.6。结果文件（`results/` 不入库）在 `results/challenge2/drive/g6_v4_*.json`、`g6_pair_*.json`、`g5_speed20_A.json`。

**原则**：所有改动保持向后兼容（默认参数下行为与原 Lab 8 相同），`make check` 和 Lab 8 Task 1 的演示命令仍可用。

**完成标准**：G1–G6 全部通过，标定得到的 $T_{\text{step}}$ 回填 SPEC 的预设值。

---

## 6. 汇合：第 6 步 `ros2_executor` + CBS 跑通场景 H
- **交付**：rclpy 节点。20 Hz 循环：读 TF/odom/真值 → 新鲜度检查 → `ExecutorCore.update_pose` → 到达确认 → `releasable/start` → 发 `FollowPath`（单条边）；车距监控（< 0.34 m 记违规，< 0.3048 m 急停）；限速注入；collision monitor 介入统计；日志格式与 2D 相同。
- **测试**：先在 Gazebo 中用固定动作请求复现"A 减速 / B 被拦 / C 推进"，再用 CBS + ADG 跑场景 H。
- **完成标准**：场景 H 的 4 项可观测条件全部满足（SPEC §3.3），三次重复都通过；然后跑 Gazebo 基线场景并**锁定执行器接口**。
- **场景 H 结果（2026-12-10）**：`python3 -m marl_swap.ros2_executor run --scenario marl_swap/data/scenario_h.json --method follow|cbs_adg`；机器人出生位姿由 `spawn-file` 生成后经 `ROBOTS=` 传给 `make sim/localise`。离线用运动学替身（`marl_swap/kinematic.py`）测试同一个 Controller。
  - **最终配置下固定动作请求连续三次通过**（v2 / v3 / v4）：A 在门道边进度 0.10–0.20 处减速（限速 2.3–2.6 %）；B 的 (9,12)→(8,12) 在窗口内被执行器以 "in_transit ('B', 'A')" 拦下 18 / 10 / 17 次；C 在窗口内走完 8 / 5 / 11 条边；三车全部到达，真值最小中心距 0.376 / 0.387 / 0.379 m，无净距违规、无接触、无急停。
  - CBS + ADG（c4）：成功，B 由 ADG 等待 A（`defer`，by adg），C 在窗口内走 13 条边，最小中心距 0.464 m。
  - 调试过程中的运行（全部保留在 `results/challenge2/gazebo/`）：
    - r1：无顺序门，B 转向慢、到得晚，未被拦；
    - g1：B 被放行时按 AMCL 恰好 0.34 m，真值 0.3396 m，记为违规，因此加 4 cm 定位余量（SPEC §4.2）；
    - g2、g3、g5：通过；
    - g4：A 在 F1 的 (6,5)→(5,5) 被 AMCL 偏差（y 方向 −5 至 −6 cm）带到凸出墙边，接触墙后两次中止，急停；
    - b1（AMCL 180 束）、u2（AMCL 更新阈值 3 cm / 0.05 rad）：通过，后者采用为默认；
    - u1、v1、c2、c3：基础设施问题（Nav2 生命周期应答丢失、启动时 TF 未就绪），不是执行逻辑问题。
  - **遗留问题（2026-12-12 更新）**：F1 房间第 5 行是一条 0.53 m 宽的窄带（第 4、5 行；(5,5) 离上方凸出墙 0.175 m，(5,4) 离前墙 0.205 m）。AMCL 在这里 y 方向系统性偏低：Nav2 默认 `sigma_hit` 0.2 m 对 5 cm 误差几乎没有区分度（单束似然只差约 4 %），改为 0.05 m 后同场景偏差从 −4.4 cm 降到 −0.9 cm、p95 误差从 6.5 cm 降到 3.5 cm（已采用，`config/amcl_swap.yaml`）。剩余的 3–4 cm 误差仍会让车在 (5,5) 停得偏上；之后原地转 90°（向西转向南）时车尾扫向凸出墙，贴墙转不动，Nav2 在 40 s 后中止（或碰墙）。地图像素与 world 相差 ≤ 3 cm，凸出墙高 0.30 m、激光高 0.171 m，两者都已排除。这是定位与转弯余量的问题，与方法无关；**阶段 C 实车前必须解决**，候选方案：继续改善定位，或在网格规范中加入原地转弯余量（会改变网格并需要重新生成冻结数据集）。
- **Gazebo 基线与执行器接口锁定（2026-12-12）**：
  - 跑 Gazebo 基线时发现并修复 4 处执行器问题，之后接口锁定在 `1d6fb40`（之后 `8/` 没有改动）：
    - 起点即目标的车 arrival 记为 0（原来 `metrics()` 崩溃），`bdc6622`；
    - ROS 中在线方法的 A_valid 用执行器的扫掠间距 min_sep + 4 cm（原来规则策略选出 0.36 m 的动作被执行器拒绝），等待的车不再参与扫掠检查，`9322e48`；
    - 在线方法按 2D 的 tick 屏障决策：一次决策后，等所有在途车到达或 1.5 T_step 后再决策，等待按决策次数计（原来每个控制周期都问策略，DQN 在 S2-0010 上来回摆动 18 次），`3289762`；
    - AMCL `sigma_hit` 0.05，`1d6fb40`。
  - 代表任务（2D 中四种运行全部成功的第一个测试任务）S1-0001、S2-0010、S3-0002，各 × 无延迟 / 有延迟，加场景 H（有延迟），× 三种方法，每格一次，共 21 次：`results/challenge2/gazebo_final/`，汇总 `docs/gazebo_final_summary.json`，图 `figures/challenge2/gazebo_final_times.png`（`python3 -m marl_swap.report_figures --gazebo results/challenge2/gazebo_final`）。

    | 任务 | CBS + ADG | 规则 | DQN + VDN |
    |---|---|---|---|
    | S1-0001 无延迟 | ✗ F1 转弯中止 | 87 s | ✗ F1 转弯中止 |
    | S1-0001 有延迟 | ✗ F1 碰墙 | 105 s | 162 s |
    | S2-0010 无延迟 | 84 s | 95 s | 81 s |
    | S2-0010 有延迟 | 100 s | 96 s | 88 s |
    | S3-0002 无延迟 | ✗ F1 转弯中止 | 106 s | 111 s |
    | S3-0002 有延迟 | 123 s | 206 s | 125 s |
    | H 有延迟 | ✗ F1 转弯中止 | ✗ 超时（2D 同样超时） | 131 s |

  - 成功 15/21（CBS + ADG 3/7，规则 6/7，DQN 6/7）。6 次失败中 5 次是上面 F1 第 5 行的转弯问题（4 次 CBS，1 次 DQN；规则策略在这些任务里恰好不经过那次转弯），1 次是规则策略在 H 上超时，与 2D 结果一致。21 次全部没有车距违规，真值最小中心距 0.382 m；唯一一次接触是上面的 F1 碰墙。每格只跑一次，**不足以比较方法间的 Gazebo 成功率**，只用来验证执行链路；方法间的定量比较以 2D 冻结测试集为准。
  - 基础设施重试共 8 次（Nav2 生命周期启动失败、启动时 TF 过期、里程计未到），重试后的结果才计入；每次重试记在汇总的 `infra_retries` 中。

---

## 7. 第 7 步：DQN
- **前置**：安装 PyTorch（见 §8 的待确认事项）。
- **交付**：88 维观测构造（含单测：维度、归一化、空闲时方向与进度置零、队友排序）；共享 MLP；Double DQN + VDN（在途车保留在求和中、平局打破、终止与截断分开）；训练脚本（SPEC §5.5 超参数，按验证集选模）；2D 评测；接入 `ros2_executor` 的 Gazebo 评测。
- **测试**：小地图上的冒烟训练能学会两车让行；观测构造与回放内容的单测；固定种子下训练前几百步完全可复现。
- **完成标准**：2D 与 Gazebo 的三方对比报告和图表生成。
- **结果（2026-12-10 至 12-12）**：
  - 代码：`marl_swap/dqn_vdn.py`（只依赖 numpy：88 维观测、VDN 仲裁与平局打破、numpy 策略，2D 与 ROS 都能加载）；`marl_swap/train_dqn.py`（PyTorch：共享 MLP、带 s' 合法掩码的回放、VDN 和上的 Double DQN 目标、终止与截断分开、软更新、按验证集选模）；`marl_swap/evaluate.py --methods dqn --model`；`ros2_executor --method dqn`。单测覆盖观测布局与归一化、平局打破、掩码与终止处理、numpy / torch 一致性、固定种子可复现，以及一条规则策略会死锁、DQN 学会让行的走廊（`marl_swap/tests/test_dqn.py`）。
  - 训练：种子 0，100 万 tick，SPEC §5.5 超参数，约 40 分钟（GPU，验证用 6 个进程）。验证集（150 任务 × 2 变体）最好 295/300，在第 980k tick，冻结为 `marl_swap/data/dqn_vdn_seed0.npz`；日志 `docs/dqn_seed0_training_log.jsonl`，曲线 `figures/challenge2/dqn_training_curve.png`。
  - 2D 测试集三方对比（`docs/three_way_2d_summary.json`；图 `figures/challenge2/three_way_2d_success.png`、`three_way_2d_soc_diff.png`），成功率 %，无延迟 / 有延迟：

    | 子集 | CBS + ADG | 规则 | DQN + VDN |
    |---|---|---|---|
    | S1 | 40 / 40 | 29 / 29 | 93 / 95 |
    | S2 | 37 / 37 | 54 / 50 | 95 / 96 |
    | S3 | 87 / 87 | 69 / 64 | 99 / 100 |

    - 三种方法都没有违规；DQN 的最小中心距 0.375 m。
    - 每个子集与变体上 DQN 都显著高于两个基线（精确 McNemar，p < 0.001），没有任何任务是基线成功而 DQN 失败。
    - 代价是 SoC：在两方都成功的任务上，DQN 比 CBS 多 2–15 tick（S1 最多，+11.6 / +15.1），比规则多 1–10 tick；makespan 基本持平。
    - 屏蔽介入：S1、S2 每回合约 10 次，S3 约 3 次，说明 DQN 的安全在相当程度上依赖中央屏蔽，报告中要写明。
    - 决策耗时均值约 0.2 ms，p99 < 0.45 ms。
  - Gazebo：见第 6 步的 21 次表格。DQN 6/7 成功（包括场景 H，131 s），唯一失败是 F1 转弯问题。
  - 仍待完成：只训练了 1 个种子（SPEC §5.5 允许，报告中注明）；F1 第 5 行转弯问题（第 6 步遗留问题）。

---

## 8. 已确认事项（2026-12-09）

1. **第 0 步的接口**（§3）：已接受。
2. **PyTorch**：使用 GPU 版，安装在虚拟环境 `~/.venvs/marl_swap` 中（见 §2）。
3. **修改 Lab 8 原文件**：Gazebo 线原地修改 Lab 8 的启动文件（实际为 `launch/navigation.launch.py`、`launch/nav.launch.py`）、`config/static/nav2.yaml`、`scripts/sim_assets.py` 和 `Makefile`，并保持默认行为不变。
