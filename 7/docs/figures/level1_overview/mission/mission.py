"""Level 1: the mission is two phases, EXPLORE then PARK.  python3 docs/figures/level1_overview/mission/mission.py

Shows (paths from the lab folder 7/): blind/blind_search.py run(), phase_explore(), phase_park(),
  save_result()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XL, BUS_R = 0.0, -4.4, 4.4
Y = dict(start=0.0, ready=-1.1, explore=-2.45, found=-4.0, park=-5.85, parked=-7.4, end=-8.85, result=-10.3)

f.box("start", X0, Y["start"], "make blind", kind="good")
f.box("ready", X0, Y["ready"], "Wait until ready", "map, costmap, TF, camera, Nav2")
f.box("explore", X0, Y["explore"], "Phase 1: EXPLORE",
      "find every sign without a given map,\nread each one at its room entrance\n→ Level 2", expand=True)
f.diamond("found", X0, Y["found"], "All 3\nentrances\nconfirmed?")
f.box("target", XL, Y["park"], "target_fruit", "config/sim_mission.yaml", kind="data")
f.box("park", X0, Y["park"], "Phase 2: PARK",
      "go to the target fruit's entrance,\nread its sign again, drive in\n→ Level 2", expand=True)
f.diamond("parked", X0, Y["parked"], "Parked and\nverified?")
f.box("done", X0, Y["end"], "MISSION COMPLETE", kind="good")
f.box("stop", BUS_R, Y["end"], "MISSION STOPPED", "robot stopped, no guessing", kind="bad")
f.box("result", (X0 + BUS_R) / 2, Y["result"], "Result file", "blind/results/blind_*.json", kind="data")

f.path([f.port("start", "s"), f.port("ready", "n")])
f.path([f.port("ready", "s"), f.port("explore", "n")])
f.path([f.port("explore", "s"), f.port("found", "n")])
f.path([f.port("found", "s"), f.port("park", "n")], "yes: fruit → entrance pose, × 3")
f.path([f.port("target", "e"), f.port("park", "w")], dashed=True)
f.path([f.port("park", "s"), f.port("parked", "n")])
f.path([f.port("parked", "s"), f.port("done", "n")], "yes")

f.path([f.port("found", "e"), (BUS_R, Y["found"]), f.port("stop", "n")], "no", offset=(0, 0.18), ha="center")
f.path([f.port("parked", "e"), (BUS_R, Y["parked"])], "no", offset=(0, 0.18), ha="center", arrow=False)

ym = (Y["end"] + Y["result"]) / 2
xr = f.nodes["result"][0]
f.path([f.port("done", "s"), (X0, ym), (xr, ym), f.port("result", "n")], "always written", at=2,
       offset=(0.12, 0.0))
f.path([f.port("stop", "s"), (BUS_R, ym), (xr, ym)], arrow=False)

f.save(__file__)
