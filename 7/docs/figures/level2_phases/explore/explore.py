"""Level 2: the EXPLORE loop.  python3 docs/figures/level2_phases/explore/explore.py

Shows (paths from the lab folder 7/): blind/blind_search.py phase_explore(), pending_id(), move_to_view();
  blind/coverage.py next_room_look(), next_view(), room_box_mask(); blind/config.yaml
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XL, XR = 0.0, -3.7, 3.7       # main, left and right columns
BUS_L, BUS_R = -5.7, 5.9          # loop-back bus (left) and exit bus (right)
Y = dict(start=0.0, spin=-1.1, loop=-2.05, done=-3.15, pend=-4.85, room=-6.55,
         look=-8.4, nav=-9.75, fail=-11.25, end=-12.85)

f.box("start", X0, Y["start"], "Start EXPLORE", kind="good")
f.box("spin", X0, Y["spin"], "Initial spin", "4 × 90° in place: first map, first camera look")
f.dot("loop", X0, Y["loop"])
f.diamond("done", X0, Y["done"], "3 entrances\nconfirmed or\n900 s up?")
f.diamond("pend", X0, Y["pend"], "Sign sighted\nbut not\nconfirmed?")
f.box("confirm", XL, Y["pend"], "Confirm entrance", "drive to its entrance,\nread 3 frames, store pose\n→ confirm_entrance", expand=True)
f.diamond("room", X0, Y["room"], "Room not yet\nlooked into?")
f.diamond("wall", XR, Y["room"], "Unseen wall or\nunmapped space\nleft?")
f.box("look", X0, Y["look"], "Room look", "corridor stop outside its door\n→ room_look", expand=True)
f.box("net", XR, Y["look"], "Safety net", "best view of unseen walls\nor unmapped space\n→ safety_net",
      kind="fallback", expand=True)
f.box("nav", X0, Y["nav"], "Navigate", "Nav2; camera watches for signs")
f.diamond("fail", X0, Y["fail"], "6 failures\nin a row?")
f.diamond("all", XR, Y["fail"], "All 3\nentrances\nconfirmed?")
f.box("park", XR - 1.55, Y["end"], "PARK phase", "name rooms room_1..3 first", kind="good")
f.box("abort", XR + 1.75, Y["end"], "MISSION STOPPED", kind="bad")

# main path
f.path([f.port("start", "s"), f.port("spin", "n")])
f.path([f.port("spin", "s"), f.port("loop", "n")], arrow=False)
f.path([f.port("loop", "s"), f.port("done", "n")])
f.path([f.port("done", "s"), f.port("pend", "n")], "no")
f.path([f.port("pend", "s"), f.port("room", "n")], "no")
f.path([f.port("room", "s"), f.port("look", "n")], "yes")
f.path([f.port("look", "s"), f.port("nav", "n")])
f.path([f.port("nav", "s"), f.port("fail", "n")], "failed: blacklist the stop")

f.path([f.port("pend", "w"), f.port("confirm", "e")], "yes", offset=(0, 0.18), ha="center")
f.path([f.port("room", "e"), f.port("wall", "w")], "no", offset=(0, 0.18), ha="center")
f.path([f.port("wall", "s"), f.port("net", "n")], "yes")
xn, yn = f.port("net", "s")
f.path([(xn, yn), (xn, Y["nav"]), f.port("nav", "e")])

# loop back (left)
xc, yc = f.port("confirm", "n")
f.path([(xc, yc), (xc, Y["loop"])], arrow=False)
f.path([f.port("nav", "w"), (BUS_L, Y["nav"]), (BUS_L, Y["loop"])],
       "arrived: room looked into, wait 1 s\nor a new sign sighted", at=0, offset=(0, 0.4), ha="center", arrow=False)
f.path([f.port("fail", "w"), (BUS_L, Y["fail"]), (BUS_L, Y["nav"])], "no", at=0,
       offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_L, Y["loop"]), f.port("loop", "w")])
f.bus_label(BUS_L, (Y["loop"] + Y["nav"]) / 2, "next round", side="left")

# leaving the loop (right)
f.path([f.port("done", "e"), (BUS_R, Y["done"]), (BUS_R, Y["fail"])], "yes", at=0,
       offset=(0, 0.18), ha="center", arrow=False)
f.path([f.port("wall", "e"), (BUS_R, Y["room"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_R, Y["fail"]), f.port("all", "e")])
f.path([f.port("fail", "e"), f.port("all", "w")], "yes", offset=(0, 0.18), ha="center")
xa, ya = f.port("all", "s")
f.path([(xa, ya), (xa, ya - 0.3), (f.nodes["park"][0], ya - 0.3), f.port("park", "n")], "yes",
       at=1, offset=(-0.1, 0.16), ha="right")
f.path([(xa, ya - 0.3), (f.nodes["abort"][0], ya - 0.3), f.port("abort", "n")], "no",
       at=0, offset=(0.1, 0.16), ha="left")
f.bus_label(BUS_R, (Y["done"] + Y["fail"]) / 2, "exit loop", side="right")

f.save(__file__)
