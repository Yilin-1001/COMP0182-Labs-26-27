"""Level 3: the source files, what each is for, and who imports whom.
python3 docs/figures/level3_code/modules/modules.py

Shows (paths from the lab folder 7/): imports between blind/blind_search.py, coverage.py, room_geometry.py,
  vision.py, grid.py; scripts/spawn.py; blind/config.yaml
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
Y = dict(cfg=0.0, cbus=-0.95, main=-1.85, ibus=-2.85, mods=-3.75, gbus=-4.75, grid=-5.65)
XA, XB, XC = -4.9, 0.0, 4.9
BUS_L, BUS_R = -7.6, 7.6

f.box("cfg", -3.3, Y["cfg"], "blind/config.yaml", "thresholds, timeouts, distances", kind="data", mono=True)
f.box("task", 3.3, Y["cfg"], "task files", "config/sim_mission.yaml: target_fruit\n"
      "config/static/sim_task.yaml: marker key, size", kind="data")
f.box("main", XB, Y["main"], "blind_search.py", "ROS node BlindSearch: callbacks,\nEXPLORE and PARK, driving, result file",
      mono=True, expand=True)
f.box("cov", XA, Y["mods"], "coverage.py", "where to look next: room looks,\nsafety-net views, camera coverage", mono=True)
f.box("rg", XB, Y["mods"], "room_geometry.py", "door line, entrance pose,\nparking pose, room order", mono=True)
f.box("vis", XC, Y["mods"], "vision.py", "ArUco detection, PnP,\nper-sign observation tracks", mono=True)
f.box("grid", (XA + XB) / 2, Y["grid"], "grid.py",
      "occupancy grid, ray casting, line of sight,\nwall normal, reachability", mono=True)
f.box("spawn", XC, Y["grid"], "scripts/spawn.py", "where make sim spawned the robot", kind="data", mono=True)

# settings read at start-up
f.path([f.port("cfg", "s"), (-3.3, Y["cbus"]), (XB, Y["cbus"])], arrow=False)
f.path([f.port("task", "s"), (3.3, Y["cbus"]), (XB, Y["cbus"])], arrow=False)
f.path([(XB, Y["cbus"]), f.port("main", "n")], "read at start-up", offset=(0.12, 0.0))

# imports
xm, ym = f.port("main", "s")
f.path([(xm, ym), (xm, Y["ibus"])], arrow=False)
f.path([(xm, Y["ibus"]), (XA, Y["ibus"]), f.port("cov", "n")], "imports", at=0, offset=(0, 0.18), ha="center")
f.path([(xm, Y["ibus"]), f.port("rg", "n")])
f.path([(xm, Y["ibus"]), (XC, Y["ibus"]), f.port("vis", "n")])
xg = f.nodes["grid"][0]
f.path([f.port("cov", "s"), (XA, Y["gbus"]), (xg, Y["gbus"]), f.port("grid", "n")], "both use", at=1,
       offset=(0, 0.18), ha="center")
f.path([f.port("rg", "s"), (XB, Y["gbus"]), (xg, Y["gbus"])], arrow=False)
f.path([f.port("main", "w"), (BUS_L, Y["main"]), (BUS_L, Y["grid"]), f.port("grid", "w")], dashed=True)
f.bus_label(BUS_L, (Y["main"] + Y["grid"]) / 2, "Grid, wall_facing", side="left")
f.path([f.port("main", "e"), (BUS_R, Y["main"]), (BUS_R, Y["grid"]), f.port("spawn", "e")], dashed=True)
f.bus_label(BUS_R, (Y["main"] + Y["grid"]) / 2, "read_record (SIM only)", side="right")

f.save(__file__)
