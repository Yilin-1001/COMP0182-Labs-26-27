"""Level 3: phase_park() in code.  python3 docs/figures/level3_code/calls_park/calls_park.py

Shows (paths from the lab folder 7/): blind/blind_search.py phase_park(), go(), stop_robot(),
  confirm_reading(), dwell(), marker_geometry(), lidar_range_towards(), entrance_plan();
  blind/room_geometry.py park_pose()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XL, XR, BUS_R = 0.0, -3.4, 3.4, 6.9
Y = dict(start=0.0, one=-1.35, go=-2.75, read=-3.95, ok=-5.3, geo=-6.6, lidar=-7.8, agree=-9.25,
         fuse=-10.75, merge=-11.6, plan=-12.4, pp=-14.0, found=-15.45, drive=-16.8, end=-18.0)

f.box("start", X0, Y["start"], "phase_park()", "entrances (3) + target_fruit", kind="good", mono=True)
f.diamond("one", X0, Y["one"], "exactly one room\nholds target_fruit?")
f.box("go", X0, Y["go"], "go(view)", "skipped if already within 0.15 m, 0.2 rad\n→ calls_go", mono=True,
      expand=True)
f.box("read", X0, Y["read"], "stop_robot();\nconfirm_reading(mid)", "3 consecutive frames newer than now",
      mono=True)
f.diamond("ok", X0, Y["ok"], "3 frames\nread?")
f.box("geo", X0, Y["geo"], "dwell();\nmarker_geometry(mid, since_ns)", "still frames since arrival → cam_xy",
      mono=True)
f.box("lidar", X0, Y["lidar"], "lidar_range_towards(cam_xy)", "median LiDAR range along that bearing",
      mono=True)
f.diamond("agree", X0, Y["agree"], "LiDAR and camera\nwithin 0.3 m?")
f.box("fl", XL, Y["fuse"], "fused_xy = LiDAR point", "camera bearing, LiDAR range", mono=True, w=4.2)
f.box("fc", XR, Y["fuse"], "fused_xy = cam_xy", "disagree, or no LiDAR range", mono=True, w=4.2,
      kind="fallback")
f.box("plan", X0, Y["plan"], "entrance_plan(mid, since_ns,\n  marker_xy=fused_xy)", "door line and side walls",
      mono=True)
f.box("pp", X0, Y["pp"], "park_pose(grid, costmap, profile)",
      'door found: "lidar_map", 0.45 m from the back wall,\n0.30 m inside the door and from the sides;\n'
      'no door: "vision_fallback", 0.8 m from the sign', mono=True, tag="room_geometry.py")
f.diamond("found", X0, Y["found"], "pose\nfound?")
f.box("drive", X0, Y["drive"], "go(park); stop_robot()", "→ calls_go", mono=True, expand=True)
f.box("done", X0, Y["end"], "return room", 'result["park"] = pose, method, sensor check', kind="good",
      mono=True)
f.box("stop", BUS_R, Y["end"], "raise MissionError", "main() stops the robot", kind="bad", mono=True)

for a, b, lab in (("start", "one", None), ("one", "go", "yes"), ("go", "read", None), ("read", "ok", None),
                  ("ok", "geo", "yes"), ("geo", "lidar", None), ("lidar", "agree", None), ("pp", "found", None),
                  ("found", "drive", "yes"), ("drive", "done", None)):
    f.path([f.port(a, "s"), f.port(b, "n")], lab)
f.path([f.port("agree", "w"), (XL, Y["agree"]), f.port("fl", "n")], "yes", offset=(0, 0.18), ha="center")
f.path([f.port("agree", "e"), (XR, Y["agree"]), f.port("fc", "n")], "no", offset=(0, 0.18), ha="center")
f.path([f.port("fl", "s"), (XL, Y["merge"]), (X0, Y["merge"])], arrow=False)
f.path([f.port("fc", "s"), (XR, Y["merge"]), (X0, Y["merge"])], arrow=False)
f.path([(X0, Y["merge"]), f.port("plan", "n")])
f.path([f.port("plan", "s"), f.port("pp", "n", dy=0.27)])

# every failure raises (right bus)
for name in ("one", "ok", "found"):
    f.path([f.port(name, "e"), (BUS_R, Y[name])], "no", offset=(0, 0.18), ha="center", arrow=False)
for name in ("go", "drive"):
    f.path([f.port(name, "e"), (BUS_R, Y[name])], "raises" if name == "go" else None, offset=(0, 0.18),
           ha="center", arrow=False, dashed=True)
f.path([(BUS_R, Y["one"]), f.port("stop", "n")])
f.bus_label(BUS_R, (Y["one"] + Y["found"]) / 2, "stop: no guessing", side="right")

f.save(__file__)
