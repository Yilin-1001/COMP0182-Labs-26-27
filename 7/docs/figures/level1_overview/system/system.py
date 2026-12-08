"""Level 1: the programs blind search needs, and what it sends out.
python3 docs/figures/level1_overview/system/system.py

Shows (paths from the lab folder 7/): Makefile targets sim, mapping, nav, decode, blind; blind/blind_search.py
  BlindSearch topics and outputs
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
XL, X0, XR = -6.0, 0.0, 6.0
BUS_L, BUS_R = -2.9, 2.9
YL = [0.0, -1.15, -2.3, -3.45]
YR = [-0.6, -1.725, -2.85]
YC = -1.725

f.label(XL, 0.75, "started first, one terminal each", ha="center", color="#555555")
f.box("sim", XL, YL[0], "make sim", "Gazebo robot: LiDAR, odometry, camera", kind="data")
f.box("map", XL, YL[1], "make mapping", "RTAB-Map SLAM: live map, map frame", kind="data")
f.box("nav", XL, YL[2], "make nav", "Nav2: costmap, drives to a goal", kind="data")
f.box("dec", XL, YL[3], "make decode", "camera frames as images", kind="data")
f.box("blind", X0, YC, "make blind", "blind_search.py\n→ Level 2", expand=True)
f.label(XR, 0.15, "outputs", ha="center", color="#555555")
f.box("goals", XR, YR[0], "Navigation goals", "to Nav2: drive, spin, back up\n(cmd_vel only to stop or escape)")
f.box("rviz", XR, YR[1], "Debug markers", "signs, goals, camera coverage (RViz)")
f.box("json", XR, YR[2], "Result file", "blind/results/blind_*.json")

for name, y, text in (("sim", YL[0], "scan, odom"), ("map", YL[1], "/map, TF"),
                      ("nav", YL[2], "costmap"), ("dec", YL[3], "images")):
    f.path([f.port(name, "e"), (BUS_L, y)], text, offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_L, YL[0]), (BUS_L, YL[3])], arrow=False)
f.path([(BUS_L, YC), f.port("blind", "w")])
f.path([f.port("blind", "e"), (BUS_R, YC)], arrow=False)
f.path([(BUS_R, YR[0]), (BUS_R, YR[2])], arrow=False)
for name, y in (("goals", YR[0]), ("rviz", YR[1]), ("json", YR[2])):
    f.path([(BUS_R, y), f.port(name, "w")])

f.save(__file__)
