"""Level 3: confirm_entrance() in code.  python3 docs/figures/level3_code/calls_confirm/calls_confirm.py

Shows (paths from the lab folder 7/): blind/blind_search.py confirm_entrance(), entrance_plan(),
  marker_geometry(), move_to_view(), arrived(), stop_robot(), confirm_reading(); blind/room_geometry.py
  room_profile(), view_pose(), room_box(); blind/vision.py MarkerTrack.estimate(); blind/grid.py wall_facing(),
  cast_rays(), line_of_sight()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XR, BUS_L = 0.0, 5.6, -4.3
Y = dict(start=0.0, trip=-0.95, plan=-1.95, none=-5.5, move=-7.0, arr=-8.4, read=-9.85, got=-11.25,
         refine=-12.65, end=-14.0, out=-15.35)

f.box("start", X0, Y["start"], "confirm_entrance(mid)", kind="good", mono=True)
f.dot("trip", X0, Y["trip"])
f.box("plan", X0, Y["plan"], "entrance_plan(mid, failed)", "sign → door line → entrance view", mono=True)
f.diamond("none", X0, Y["none"], "view found?")
f.box("give", XR, Y["none"], "return False",
      "first trip: deferred[mid] = count,\nretry after 10 more sightings;\nlater trip: give up",
      kind="fallback", mono=True)
f.box("move", X0, Y["move"], "move_to_view(view)", "first trip: confirm_attempts += 1\n→ calls_move_to_view",
      mono=True, expand=True)
f.diamond("arr", X0, Y["arr"], "arrived(*view)?", mono=True)
f.box("read", X0, Y["read"], "stop_robot();\nconfirm_reading(mid)", "3 consecutive frames newer than now",
      mono=True)
f.diamond("got", X0, Y["got"], "3 frames\nread?")
f.box("refine", X0, Y["refine"], "entrance_plan(mid,\n  since_ns=arrived)", "refined pose from still, close frames",
      mono=True)
f.box("store", X0, Y["end"], "entrances[mid] = {...}", "sign_axes[mid] = (sign, facing)\nroom_boxes[mid] = room_box(profile)\nreturn True",
      kind="good", mono=True)
f.box("fail", XR, Y["out"], "return False", "3 trips failed", kind="data", mono=True)

# inside entrance_plan()
GX0, GX1 = 3.0, 8.4
GTOP, GSTEP = 0.0, 1.2
f.group(GX0, GTOP - 0.55 - 3 * GSTEP, GX1, GTOP, "inside entrance_plan()")
gx = (GX0 + GX1) / 2
for i, (fn, what, tag) in enumerate((
        ("marker_geometry()", "MarkerTrack.estimate() + wall_facing()", "blind_search.py"),
        ("room_profile()", "cast_rays() sideways → t_door", "room_geometry.py"),
        ("view_pose()", "free, low cost, line_of_sight()", "room_geometry.py"))):
    f.box(f"g{i}", gx, GTOP - 0.95 - i * GSTEP, fn, what, mono=True, tag=tag, h=0.62, w=4.9)
    if i:
        f.path([f.port(f"g{i - 1}", "s"), f.port(f"g{i}", "n", dy=0.27)])
f.path([f.port("plan", "e"), (GX0, Y["plan"])], dashed=True, arrow=False)

for a, b, lab in (("start", "trip", None), ("trip", "plan", None), ("plan", "none", None), ("none", "move", "yes"),
                  ("move", "arr", None), ("arr", "read", "yes"), ("read", "got", None), ("got", "refine", "yes"),
                  ("refine", "store", None)):
    f.path([f.port(a, "s"), f.port(b, "n")], lab, arrow=a != "start")
f.path([f.port("none", "e"), f.port("give", "w")], "no", offset=(0, 0.18), ha="center")

# next trip (left bus)
f.path([f.port("arr", "w"), (BUS_L, Y["arr"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([f.port("got", "w"), (BUS_L, Y["got"]), (BUS_L, Y["trip"]), f.port("trip", "w")], "no",
       offset=(0, 0.18), ha="center")
f.bus_label(BUS_L, (Y["trip"] + Y["got"]) / 2, "failed.append(view); next trip (3 at most)")
f.path([(BUS_L, Y["got"]), (BUS_L, Y["out"]), f.port("fail", "w")], "after the 3rd trip", at=1,
       offset=(0, 0.18), ha="center", dashed=True)

f.save(__file__)
