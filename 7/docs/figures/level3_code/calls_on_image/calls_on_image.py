"""Level 3: on_image(), run for every camera frame.  python3 docs/figures/level3_code/calls_on_image/calls_on_image.py

Shows (paths from the lab folder 7/): blind/blind_search.py on_image(), is_still(); blind/vision.py
  make_detector(), default_intrinsics(), observe(), marker_in_camera(), MarkerTrack.add(); blind/coverage.py
  CameraCoverage.mark()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XR = 0.0, 4.6
Y = dict(start=0.0, cam=-1.4, join=-2.6, det=-3.45, frame=-4.75, tf=-6.05, tfok=-7.45, obs=-9.3, turn=-11.0,
         mark=-12.8, end=-14.0)

f.box("start", X0, Y["start"], "on_image(msg)", "executor thread, every camera frame", kind="good", mono=True)
f.diamond("cam", X0, Y["cam"], "camera_matrix\nknown?", mono=True)
f.box("intr", XR, Y["cam"], "default_intrinsics(hfov)", "no camera_info after 3 s\n(before that: return)",
      kind="fallback", mono=True, tag="vision.py", w=4.6)
f.dot("join", X0, Y["join"])
f.box("det", X0, Y["det"], "detect(image); is_still()", "ArUco corners and ids; robot stopped?", mono=True)
f.box("frame", X0, Y["frame"], "frames.append(Frame)", "ids seen + still flag, last_seen_ns[mid]\n"
      "read by pending_id(), confirm_reading()", mono=True)
f.box("tf", X0, Y["tf"], "lookup_transform(map ← camera)", "at the image stamp, 0.15 s timeout", mono=True)
f.diamond("tfok", X0, Y["tfok"], "TF found?")
f.box("ret", XR, Y["tfok"], "return", "frame logged, no geometry", kind="data", mono=True, w=4.6)
f.box("obs", X0, Y["obs"], "for each sign: observe(…)",
      "marker_in_camera(): solvePnP IPPE_SQUARE\n→ sign pose in map; tracks[mid].add(obs)",
      mono=True, tag="vision.py")
f.diamond("turn", X0, Y["turn"], "map known and turning\nslower than 0.6 rad/s?")
f.box("mark", X0, Y["mark"], "coverage.mark(grid, x, y, cam_yaw)", "walls in the camera cone count as seen",
      mono=True, tag="coverage.py")
f.box("done", X0, Y["end"], "done", "next frame", kind="good")

for a, b, lab in (("start", "cam", None), ("cam", "join", "yes"), ("det", "frame", None), ("frame", "tf", None),
                  ("tf", "tfok", None), ("tfok", "obs", "yes"), ("obs", "turn", None), ("turn", "mark", "yes"),
                  ("mark", "done", None)):
    f.path([f.port(a, "s"), f.port(b, "n", dy=0.27 if b in ("obs", "mark") else 0)], lab, arrow=b != "join")
f.path([f.port("join", "s"), f.port("det", "n")])
f.path([f.port("cam", "e"), f.port("intr", "w")], "no", offset=(0, 0.18), ha="center")
xi, yi = f.port("intr", "s")
f.path([(xi, yi), (xi, Y["join"]), f.port("join", "e")])
f.path([f.port("tfok", "e"), f.port("ret", "w")], "no", offset=(0, 0.18), ha="center")
xd = -3.9
f.path([f.port("turn", "w"), (xd, Y["turn"]), (xd, Y["end"]), f.port("done", "w")], "no", at=0,
       offset=(0, 0.18), ha="center")

f.save(__file__)
