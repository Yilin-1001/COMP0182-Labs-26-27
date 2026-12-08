# Blind search 流程图（三层）

从粗到细，分三层解释 `make blind`。每张图只讲一件事；需要展开的步骤用粗边框标出，在下一张图里单独展开。

| 层 | 文件夹 | 回答的问题 |
|---|---|---|
| Level 1 | [level1_overview/](level1_overview/README.md) | 整个任务分哪两个阶段？它依赖哪些正在运行的程序？ |
| Level 2 | [level2_phases/](level2_phases/README.md) | EXPLORE 和 PARK 内部分别怎么走？ |
| Level 3 | [level3_code/](level3_code/README.md) | 代码里哪个函数调用哪个函数，按什么顺序？ |

## 图例

所有图都是同一种流程图：从上往下读，只有横平竖直的连线。

| 形状 / 颜色 | 含义 |
|---|---|
| 蓝色圆角框 | 一个步骤（Level 3 中标题是函数调用） |
| 黄色菱形 | 判断，出口线上写 yes / no |
| 绿色框 | 开始或成功 |
| 红色框 | 任务停止 |
| 橙色框 | 失败后的补救或兜底（safety net） |
| 灰色框 | 数据、配置文件或返回值 |
| 粗边框 | 这一步在另一张图里展开（框里写着 → 图名） |
| 左侧竖线 | 回到循环开头（"next round" / "next trip"） |
| 右侧竖线 | 离开循环或失败出口 |
| 虚线 | 只在出错时才走，或者只是说明关系（不是执行顺序） |
| 虚线浅灰面板 | 某个函数内部依次调用的子函数（Level 3） |
| 框左上角的灰色小字 | 函数所在的文件（不写就是 `blind_search.py`） |

## 修改和重新生成

每张图一个文件夹（如 `level3_code/calls_go/`），里面是画图脚本 `.py` 和它画出的 `.png`、`.pdf`。所有脚本共用 [`flowchart.py`](flowchart.py)，只需要 matplotlib。修改后运行：

```bash
python3 blind/figures/render.py                 # 全部
python3 blind/figures/render.py level2          # 只画 level2_phases
python3 blind/figures/level3_code/calls_go/calls_go.py   # 只画一张
```

每个脚本会在自己的文件夹里写出 `.png`（供 README 使用）和 `.pdf`（供报告使用）。
