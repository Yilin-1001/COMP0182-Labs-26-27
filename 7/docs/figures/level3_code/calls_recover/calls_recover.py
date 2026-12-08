"""Level 3: recover(), after a failed drive.  python3 docs/figures/level3_code/calls_recover/calls_recover.py

Shows (paths from the lab folder 7/): blind/blind_search.py recover(), footprint_blocked(),
  nearest_obstacle(), _behaviour(), rotate_by(), escape_from_wall()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XL, BUS_R = 0.0, -4.4, 4.6
Y = dict(start=0.0, blk=-1.45, back=-2.9, ok1=-4.2, rot=-5.6, ok2=-6.9, esc=-8.55)

f.box("start", X0, Y["start"], "recover()", "after a failed navigate(): move_to_view, go",
      kind="good", mono=True)
f.diamond("blk", X0, Y["blk"], "footprint_blocked()?", mono=True)
f.box("why", XL - 0.4, Y["blk"], "touching the wall zone", "costmap ≥ 99 at the robot, or\n"
      "nearest LiDAR return < 0.22 m", kind="data", w=4.1)
f.box("back", X0, Y["back"], "_behaviour(BackUp)", "Nav2 back-up 0.15 m at 0.05 m/s", mono=True)
f.diamond("ok1", X0, Y["ok1"], "succeeded?")
f.box("rot", X0, Y["rot"], "rotate_by(π/2)", "Nav2 quarter turn", mono=True)
f.diamond("ok2", X0, Y["ok2"], "succeeded?")
f.box("esc", X0, Y["esc"], "return escape_from_wall()",
      "Nav2 refuses to move: raw cmd_vel instead.\nTurn away from the nearest obstacle, creep\n"
      "≤ 0.35 m at 0.06 m/s; True if ≥ 0.22 m clear", kind="fallback", mono=True)
f.box("ok", XL, Y["esc"], "return True", kind="good", mono=True)

for a, b, lab in (("start", "blk", None), ("blk", "back", "no"), ("back", "ok1", None), ("ok1", "rot", "no"),
                  ("rot", "ok2", None), ("ok2", "esc", "no")):
    f.path([f.port(a, "s"), f.port(b, "n")], lab)
f.path([f.port("blk", "w"), f.port("why", "e")], dashed=True, arrow=False)

# moved clear (left)
f.path([f.port("ok1", "w"), (XL, Y["ok1"]), f.port("ok", "n")], "yes", at=0, offset=(0, 0.18), ha="center")
f.path([f.port("ok2", "w"), (XL, Y["ok2"])], "yes", offset=(0, 0.18), ha="center", arrow=False)

# already against the wall (right bus)
f.path([f.port("blk", "e"), (BUS_R, Y["blk"]), (BUS_R, Y["esc"]), f.port("esc", "e")], "yes", at=0,
       offset=(0, 0.18), ha="center")
f.bus_label(BUS_R, (Y["blk"] + Y["esc"]) / 2, "Nav2 behaviours would refuse", side="right")

f.save(__file__)
