"""Level 2: what happens with every camera frame, in both phases.
python3 docs/figures/level2_phases/perception/perception.py

Shows (paths from the lab folder 7/): blind/blind_search.py on_image(), is_still(); blind/vision.py observe(),
  MarkerTrack; blind/coverage.py CameraCoverage.mark()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
XA, XB, XC = -4.2, 0.0, 4.2      # frame log, sign tracks, camera coverage
Y = dict(frame=0.0, split=-0.85, detect=-1.65, split2=-2.5, work=-3.3, data=-4.75, use=-6.2)

f.box("frame", XB, Y["frame"], "Every camera frame", "background, during EXPLORE and PARK", kind="data")
f.box("detect", (XA + XB) / 2, Y["detect"], "Detect ArUco signs", "ids in the marker key, corners")
f.box("pnp", XB, Y["work"], "Locate each sign", "PnP in the camera,\nthen into the map with TF")
f.box("walls", XC, Y["work"], "Mark walls in view",
      "within 3 m and 50° of frontal;\nskipped while turning fast")
f.box("log", XA, Y["data"], "Frame log", "ids per frame, last 90", kind="data")
f.box("tracks", XB, Y["data"], "Sign tracks", "observations per sign", kind="data")
f.box("cover", XC, Y["data"], "Camera coverage", "wall cells already seen", kind="data")
f.box("use1", XA, Y["use"], "Read the sign", "3 consecutive frames show it")
f.box("use2", XB, Y["use"], "Sign seen? Where?", "sighted check, position, facing")
f.box("use3", XC, Y["use"], "Where to look next", "room-look and safety-net scores")

xf, yf = f.port("frame", "s")
f.path([(xf, yf), (xf, Y["split"])], arrow=False)
xd = f.nodes["detect"][0]
f.path([(xf, Y["split"]), (xd, Y["split"]), f.port("detect", "n")])
f.path([(xf, Y["split"]), (XC, Y["split"]), f.port("walls", "n")])
xs, ys = f.port("detect", "s")
f.path([(xs, ys), (xs, Y["split2"])], arrow=False)
f.path([(xs, Y["split2"]), (XA, Y["split2"]), f.port("log", "n")])
f.path([(xs, Y["split2"]), (XB, Y["split2"]), f.port("pnp", "n")])
f.path([f.port("pnp", "s"), f.port("tracks", "n")])
f.path([f.port("walls", "s"), f.port("cover", "n")])
for a, b in (("log", "use1"), ("tracks", "use2"), ("cover", "use3")):
    f.path([f.port(a, "s"), f.port(b, "n")], "used by")

f.save(__file__)
