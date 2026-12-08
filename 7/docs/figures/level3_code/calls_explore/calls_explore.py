"""Level 3: phase_explore() in code.  python3 docs/figures/level3_code/calls_explore/calls_explore.py

Shows (paths from the lab folder 7/): blind/blind_search.py phase_explore(), pending_id(), confirm_entrance(),
  move_to_view(), rotate_by(), dwell(), name_rooms(); blind/coverage.py next_room_look(), next_view(),
  room_regions(), sign_rooms(), room_box_mask(), CameraCoverage.candidates(), CameraCoverage._visible_wall_rays();
  blind/room_geometry.py rooms_left_to_right()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XL, XR = 0.0, -4.1, 4.0
BUS_L, BUS_R = -6.6, 6.5
Y = dict(start=0.0, spin=-1.1, loop=-2.05, done=-3.2, pend=-4.95, room=-7.05,
         look=-8.6, nav=-10.05, fail=-11.7, end=-13.35)

f.box("start", X0, Y["start"], "phase_explore()", kind="good", mono=True)
f.box("spin", X0, Y["spin"], "rotate_by(π/2) × 4", "start spin (Nav2 Spin)", mono=True)
f.dot("loop", X0, Y["loop"])
f.diamond("done", X0, Y["done"], "3 entrances\nor deadline?")
f.diamond("pend", X0, Y["pend"], "pending_id()\nreturns a sign?", mono=True)
f.box("confirm", XL, Y["pend"], "confirm_entrance(mid)", "→ calls_confirm", mono=True, expand=True)
f.diamond("room", X0, Y["room"], "next_room_look()\nreturns a room?", mono=True)
f.diamond("wall", XR, Y["room"], "next_view()\nreturns a stop?", mono=True)
f.box("look", X0, Y["look"], "goal = room stop", 'tier "room"', mono=True)
f.box("net", XR, Y["look"], "goal = next_view stop", 'tier "safety-net/…"\nroom_boxes: never in a confirmed room',
      mono=True, kind="fallback")
f.box("nav", X0, Y["nav"], "move_to_view(goal,\n  interrupt=pending_id)", "→ calls_move_to_view", mono=True,
      expand=True)
f.diamond("fail", X0, Y["fail"], "failures ≥ 6?", mono=True)
f.diamond("all", XR, Y["fail"], "all 3\nconfirmed?")
f.box("park", XR - 1.75, Y["end"], "name_rooms()", "rooms_left_to_right()\nthen phase_park()", kind="good",
      mono=True)
f.box("abort", XR + 1.95, Y["end"], "raise MissionError", kind="bad", mono=True)

# what next_room_look() and next_view() use (coverage.py)
f.group(BUS_L + 0.35, Y["nav"] + 0.75, -1.9, Y["room"] + 1.2, "inside, coverage.py")
for i, (fn, what) in enumerate((("room_regions()", "rooms = pockets off the corridor"),
                                ("sign_rooms()", "rooms whose sign is confirmed"),
                                ("candidates()", "reachable, low-cost stops"),
                                ("_visible_wall_rays()", "walls the camera would see"),
                                ("room_box_mask()", "floors of confirmed rooms: no stop"))):
    f.box(f"c{i}", (BUS_L + 0.35 - 1.9) / 2, Y["room"] + 0.55 - i * 0.62, fn, what, mono=True, h=0.55, w=3.9)
f.path([f.port("room", "w"), ((BUS_L + 0.35 - 1.9) / 2 + 1.95, Y["room"])], dashed=True, arrow=False)

# main path
f.path([f.port("start", "s"), f.port("spin", "n")])
f.path([f.port("spin", "s"), f.port("loop", "n")], arrow=False)
f.path([f.port("loop", "s"), f.port("done", "n")])
f.path([f.port("done", "s"), f.port("pend", "n")], "no")
f.path([f.port("pend", "s"), f.port("room", "n")], "no")
f.path([f.port("room", "s"), f.port("look", "n")], "yes")
f.path([f.port("look", "s"), f.port("nav", "n")])
f.path([f.port("nav", "s"), f.port("fail", "n")], "other result: blacklist.append(goal),\nfailures += 1")
f.path([f.port("pend", "w"), f.port("confirm", "e")], "yes", offset=(0, 0.18), ha="center")
f.path([f.port("room", "e"), f.port("wall", "w")], "no", offset=(0, 0.18), ha="center")
f.path([f.port("wall", "s"), f.port("net", "n")], "yes")
xn, yn = f.port("net", "s")
f.path([(xn, yn), (xn, Y["nav"]), f.port("nav", "e")])

# next round (left bus)
xc, yc = f.port("confirm", "n")
f.path([(xc, yc), (xc, Y["loop"])], arrow=False)
f.path([f.port("nav", "w"), (BUS_L, Y["nav"]), (BUS_L, Y["loop"])],
       '"succeeded": inspected.append(room), dwell()\n"interrupted": a sign was sighted', at=0,
       offset=(0, -0.42), ha="center", arrow=False)
f.path([f.port("fail", "w"), (BUS_L, Y["fail"]), (BUS_L, Y["nav"])], "no", at=0,
       offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_L, Y["loop"]), f.port("loop", "w")])
f.bus_label(BUS_L, (Y["loop"] + Y["pend"]) / 2, "next round", side="left")

# leaving the loop (right bus)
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
