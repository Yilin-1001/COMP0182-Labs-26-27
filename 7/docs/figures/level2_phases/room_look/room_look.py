"""Level 2: the room look, step 2 of each EXPLORE round.  python3 docs/figures/level2_phases/room_look/room_look.py

Shows (paths from the lab folder 7/): blind/coverage.py next_room_look(), room_regions(), split_free(),
  sign_rooms(), CameraCoverage.candidates(), CameraCoverage._visible_wall_rays(), CameraCoverage.unseen_faces();
  blind/blind_search.py phase_explore() (room look branch); blind/config.yaml coverage
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XL, XR = 0.0, -4.6, 4.4       # main, left and right columns
BUS_R = 6.4                       # "no room to look at" exit, towards the safety net
Y = dict(start=0.0, split=-1.3, drop=-2.75, room=-4.2, stops=-5.75, stop=-7.3, score=-8.85,
         worth=-10.45, pick=-11.95, drive=-13.2, ok=-14.65, end=-16.2)

f.box("start", X0, Y["start"], "Room look", "EXPLORE round, no sign waiting to be confirmed", kind="good")
f.box("split", X0, Y["split"], "Split the live map",
      "a 0.6 m disk cannot pass a doorway: its largest region\nis the corridor core; the rest are pockets; "
      "pockets ≥ 0.5 m² are rooms")
f.box("drop", X0, Y["drop"], "Drop finished rooms",
      "its sign is confirmed, or its centre is within 0.8 m\nof a room already looked into")
f.diamond("room", X0, Y["room"], "Any room\nleft?")
f.box("stops", X0, Y["stops"], "Candidate stops",
      "a 0.20 m lattice: reachable, Nav2 cost ≤ 45, > 0.35 m from\na failed stop, "
      "and in the corridor core only (never in a room)")
f.diamond("stop", X0, Y["stop"], "Any stop?")
f.box("score", X0, Y["score"], "Score every stop for every room",
      "rays every 2°, up to 3 m: count those that hit that room's wall,\nunseen by the camera, ≤ 50° off frontal; "
      "best 48° heading;\nscore = rays ÷ (1 + 0.5 × distance in m)")
f.diamond("worth", X0, Y["worth"], "Some room shows\n≥ 8 unseen rays?")
f.box("pick", X0, Y["pick"], "Pick the room with the top score", "goal: its best stop and heading")
f.box("drive", X0, Y["drive"], "Drive there", "Nav2; a new sign on the way interrupts")
f.diamond("ok", X0, Y["ok"], "Arrived?")
f.box("done", X0, Y["end"], "Room looked into", "wait 1 s, next EXPLORE round", kind="good")
f.box("fail", XL, Y["ok"], "Blacklist the stop", "second failure for this room:\nit counts as looked into",
      kind="fallback")
f.box("net", XR, Y["end"], "Safety net", "no room to look at this round\n→ safety_net", kind="fallback",
      expand=True)

# main path
f.path([f.port("start", "s"), f.port("split", "n")])
f.path([f.port("split", "s"), f.port("drop", "n")])
f.path([f.port("drop", "s"), f.port("room", "n")])
f.path([f.port("room", "s"), f.port("stops", "n")], "yes")
f.path([f.port("stops", "s"), f.port("stop", "n")])
f.path([f.port("stop", "s"), f.port("score", "n")], "yes")
f.path([f.port("score", "s"), f.port("worth", "n")])
f.path([f.port("worth", "s"), f.port("pick", "n")], "yes")
f.path([f.port("pick", "s"), f.port("drive", "n")])
f.path([f.port("drive", "s"), f.port("ok", "n")])
f.path([f.port("ok", "s"), f.port("done", "n")], "yes")
f.path([f.port("ok", "w"), f.port("fail", "e")], "no", offset=(0, 0.18), ha="center")

# every "no" leaves along the right bus, towards the safety net
for name in ("room", "stop", "worth"):
    f.path([f.port(name, "e"), (BUS_R, Y[name])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_R, Y["room"]), (BUS_R, Y["end"]), f.port("net", "e")])
f.bus_label(BUS_R, (Y["room"] + Y["worth"]) / 2, "returns None", side="right")

f.save(__file__)
