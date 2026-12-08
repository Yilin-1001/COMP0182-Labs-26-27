"""Level 2: the PARK phase.  python3 docs/figures/level2_phases/park/park.py

Shows (paths from the lab folder 7/): blind/blind_search.py phase_park(), go(), confirm_reading(),
  lidar_range_towards(); blind/room_geometry.py park_pose(); blind/config.yaml
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, BUS_R = 0.0, 4.4
Y = dict(start=0.0, one=-1.35, go=-2.85, read=-4.05, ok=-5.4, meas=-6.85, room=-8.15,
         pose=-9.45, found=-10.9, drive=-12.3, end=-13.5)

f.box("start", X0, Y["start"], "Start PARK", "3 confirmed entrances + target_fruit", kind="good")
f.diamond("one", X0, Y["one"], "Exactly one room\nholds target_fruit?")
f.box("go", X0, Y["go"], "Go to its entrance", "the stored, refined entrance pose")
f.box("read", X0, Y["read"], "Read the sign again", "3 consecutive fresh frames")
f.diamond("ok", X0, Y["ok"], "Target sign\nread?")
f.box("meas", X0, Y["meas"], "Measure the sign",
      "camera: direction and identity; LiDAR: range\n(LiDAR used if within 0.3 m of the camera)")
f.box("room", X0, Y["room"], "Measure the room", "door line and side walls from the LiDAR map")
f.box("pose", X0, Y["pose"], "Parking pose",
      "≥ 0.45 m from the back wall, 0.30 m inside the door,\n≥ 0.30 m from the side walls, facing the sign")
f.diamond("found", X0, Y["found"], "Pose\nfound?")
f.box("drive", X0, Y["drive"], "Drive in and verify", "within 0.25 m and 0.35 rad")
f.box("done", X0, Y["end"], "PARKED", kind="good")
f.box("stop", BUS_R, Y["end"], "MISSION STOPPED", "robot stopped, no guessing", kind="bad")

for a, b, lab in (("start", "one", None), ("one", "go", "yes"), ("go", "read", None), ("read", "ok", None),
                  ("ok", "meas", "yes"), ("meas", "room", None), ("room", "pose", None),
                  ("pose", "found", None), ("found", "drive", "yes"), ("drive", "done", None)):
    f.path([f.port(a, "s"), f.port(b, "n")], lab)

# every failure leads to the same stop (right bus)
for name in ("one", "ok", "found"):
    f.path([f.port(name, "e"), (BUS_R, Y[name])], "no", offset=(0, 0.18), ha="center", arrow=False)
for name in ("go", "drive"):
    f.path([f.port(name, "e"), (BUS_R, Y[name])], "drive failed\nafter a retry", offset=(0, 0.3),
           ha="center", arrow=False, dashed=True)
f.path([(BUS_R, Y["one"]), f.port("stop", "n")])

f.save(__file__)
