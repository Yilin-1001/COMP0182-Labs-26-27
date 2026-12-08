"""Level 3: callbacks write the shared state, the mission reads it.
python3 docs/figures/level3_code/threads/threads.py

Shows (paths from the lab folder 7/): blind/blind_search.py on_map(), on_costmap(), on_image(), on_scan(),
  on_odom(), snapshot(), pending_id(), marker_geometry(), confirm_reading(), lidar_range_towards(), is_still()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
XL, XM, XR = -5.6, 0.0, 5.6
STEP = 1.0
ROWS = ["grid", "costmap", "coverage", "tracks", "frames", "scan", "twist"]
R = {name: -i * STEP for i, name in enumerate(ROWS)}

f.label(XL, 0.95, "ROS executor threads: callbacks", ha="center", color="#555555")
f.label(XM, 0.95, "shared state, under self.lock", ha="center", color="#555555")
f.label(XR, 0.95, "main thread: run() → the two phases", ha="center", color="#555555")

# writers
f.box("on_map", XL, R["grid"], "on_map()", "/map", mono=True, w=3.4)
f.box("on_cost", XL, R["costmap"], "on_costmap()", "/global_costmap/costmap", mono=True, w=3.4)
f.box("on_image", XL, R["tracks"], "on_image()", "every camera frame\n→ calls_on_image", mono=True, w=3.4,
      h=2 * STEP + 0.75, expand=True)
f.box("on_scan", XL, R["scan"], "on_scan()", "LiDAR scan", mono=True, w=3.4)
f.box("on_odom", XL, R["twist"], "on_odom()", "odometry", mono=True, w=3.4)

# state
for name in ROWS:
    f.box(name, XM, R[name], name, kind="data", mono=True, w=2.2, h=0.6)

# readers
f.box("snap", XR, R["costmap"], "snapshot()", "copies for planning", mono=True, w=4.6, h=2 * STEP + 0.75)
f.box("signs", XR, R["tracks"], "pending_id(), marker_geometry()", "sighted? where is the sign?", mono=True, w=4.6)
f.box("read", XR, R["frames"], "confirm_reading()", "3 consecutive fresh frames", mono=True, w=4.6)
f.box("lidar", XR, R["scan"], "lidar_range_towards()", "also nearest_obstacle(), clear_range()",
      mono=True, w=4.6)
f.box("still", XR, R["twist"], "is_still()", "called inside on_image()", mono=True, w=4.6, kind="data")

for src, dst in (("on_map", "grid"), ("on_cost", "costmap"), ("on_scan", "scan"), ("on_odom", "twist")):
    f.path([f.port(src, "e"), f.port(dst, "w")], "writes" if src == "on_map" else None,
           offset=(0, 0.18), ha="center")
for dst in ("coverage", "tracks", "frames"):
    f.path([f.port("on_image", "e", dy=R[dst] - R["tracks"]), f.port(dst, "w")])
for src in ("grid", "costmap", "coverage"):
    f.path([f.port(src, "e"), f.port("snap", "w", dy=R[src] - R["costmap"])], "reads" if src == "grid" else None,
           offset=(0, 0.18), ha="center", dashed=True)
for src, dst in (("tracks", "signs"), ("frames", "read"), ("scan", "lidar"), ("twist", "still")):
    f.path([f.port(src, "e"), f.port(dst, "w")], dashed=True)

f.save(__file__)
