# Blind search flowcharts (three levels)

These figures explain `make blind` in three levels, from coarse to fine. Each figure covers one thing; a step with a thick border is expanded in a figure of its own.

| Level | Folder | Question it answers |
|---|---|---|
| Level 1 | [level1_overview/](level1_overview/README.md) | What are the two phases of the mission? Which running programs does it rely on? |
| Level 2 | [level2_phases/](level2_phases/README.md) | How does each phase, EXPLORE and PARK, proceed? |
| Level 3 | [level3_code/](level3_code/README.md) | In the code, which function calls which, and in what order? |

## Legend

All figures are the same kind of flowchart: read top to bottom; every line runs horizontally or vertically.

| Shape / colour | Meaning |
|---|---|
| Blue rounded box | A step (in Level 3 its title is a function call) |
| Yellow diamond | A decision; its outgoing lines are labelled yes / no |
| Green box | Start or success |
| Red box | The mission stops |
| Orange box | A recovery or fallback after something failed (safety net) |
| Grey box | Data, a configuration file or a return value |
| Thick border | This step is expanded in another figure (the box says → figure name) |
| Line down the left side | Back to the start of the loop ("next round" / "next trip") |
| Line down the right side | Leaving the loop, or the failure exit |
| Dashed line | Taken only on an error, or shows a relation rather than execution order |
| Dashed light panel | The sub-functions a function calls, in order (Level 3) |
| Small grey text above a box | The file the function lives in (none means `blind_search.py`) |

## Editing and redrawing

Each figure has its own folder (e.g. `level3_code/calls_go/`) holding the drawing script `.py` and the `.png` and `.pdf` it produces. All scripts share [`flowchart.py`](flowchart.py) and need only matplotlib. After editing, run:

```bash
python3 docs/figures/render.py                          # all figures
python3 docs/figures/render.py level2                   # only level2_phases
python3 docs/figures/level3_code/calls_go/calls_go.py   # a single figure
```

Each script writes its `.png` (for the READMEs) and `.pdf` (for a report) into its own folder. The `Shows:` line in each script's docstring lists the functions it draws.
