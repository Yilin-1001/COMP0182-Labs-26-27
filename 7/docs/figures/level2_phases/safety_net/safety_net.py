"""Level 2: the safety net, step 3 of each EXPLORE round.  python3 docs/figures/level2_phases/safety_net/safety_net.py

Shows (paths from the lab folder 7/): blind/coverage.py CameraCoverage.next_view() (mode "all"), pocket_mask(),
  sign_rooms(), room_box_mask(), CameraCoverage.unseen_faces(), CameraCoverage.candidates(),
  CameraCoverage._visible_wall_rays(); blind/blind_search.py phase_explore() (safety-net branch);
  blind/room_geometry.py room_box(); blind/config.yaml coverage
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XR = 0.0, 4.9                 # main column, side column for the "inside" tier
BUS_R = 7.4                       # exit: nothing left anywhere
Y = dict(start=0.0, unseen=-1.25, done=-2.7, weight=-4.15, stops=-5.6, stop=-7.15, score=-8.7,
         out=-10.45, best=-12.25, drive=-13.6, end=-15.0)

f.box("start", X0, Y["start"], "Safety net", "room look returned None this round", kind="good")
f.box("unseen", X0, Y["unseen"], "Unseen walls", "wall faces in the live map the camera\nhas not yet looked at")
f.box("done", X0, Y["done"], "Mask the finished rooms",
      "pockets that hold a confirmed sign + the measured floor\nof each confirmed room: "
      "their walls no longer count")
f.box("weight", X0, Y["weight"], "Weight the walls", "walls next to a pocket (a room-like\nnook) × 3, corridor walls × 1")
f.box("stops", X0, Y["stops"], "Candidate stops",
      "a 0.20 m lattice: reachable, Nav2 cost ≤ 45, > 0.35 m from\na failed stop, "
      "not on a finished room's floor; rooms allowed")
f.diamond("stop", X0, Y["stop"], "Any stop?")
f.box("score", X0, Y["score"], "Score every stop",
      "rays every 2°, up to 3 m: weight of each unseen wall hit (≤ 50° off\nfrontal) "
      "+ 0.3 for each ray that ends in unmapped space;\nbest 48° heading; gain < 2 drops the stop")
f.diamond("out", X0, Y["out"], "A stop left\nin the corridor?")
f.diamond("in", XR, Y["out"], "A stop left\ninside a room?")
f.box("best", X0, Y["best"], "Best corridor stop", "top score = gain ÷ (1 + 0.5 × distance)\n"
      "tier safety-net/outside")
f.box("bestin", XR, Y["best"], "Best stop in a room", "same score; only when no corridor\n"
      "stop is left; tier safety-net/inside", kind="fallback")
f.box("drive", X0, Y["drive"], "Drive there, wait 1 s", "a failed stop is blacklisted")
f.box("next", X0, Y["end"], "Next EXPLORE round", kind="good")
f.box("none", XR, Y["end"], "Returns None", "EXPLORE ends: PARK if 3 signs\nconfirmed, else STOPPED",
      kind="bad")

# main path
f.path([f.port("start", "s"), f.port("unseen", "n")])
f.path([f.port("unseen", "s"), f.port("done", "n")])
f.path([f.port("done", "s"), f.port("weight", "n")])
f.path([f.port("weight", "s"), f.port("stops", "n")])
f.path([f.port("stops", "s"), f.port("stop", "n")])
f.path([f.port("stop", "s"), f.port("score", "n")], "yes")
f.path([f.port("score", "s"), f.port("out", "n")])
f.path([f.port("out", "s"), f.port("best", "n")], "yes")
f.path([f.port("best", "s"), f.port("drive", "n")])
f.path([f.port("drive", "s"), f.port("next", "n")])

# second tier: a stop inside an unconfirmed room
f.path([f.port("out", "e"), f.port("in", "w")], "no", offset=(0, 0.18), ha="center")
f.path([f.port("in", "s"), f.port("bestin", "n")], "yes")
xb, yb = f.port("bestin", "s")
f.path([(xb, yb), (xb, Y["drive"]), f.port("drive", "e")])

# nothing left anywhere (right bus)
f.path([f.port("stop", "e"), (BUS_R, Y["stop"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([f.port("in", "e"), (BUS_R, Y["out"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_R, Y["stop"]), (BUS_R, Y["end"]), f.port("none", "e")])
f.bus_label(BUS_R, (Y["stop"] + Y["out"]) / 2, "nothing left to see", side="right")

f.save(__file__)
