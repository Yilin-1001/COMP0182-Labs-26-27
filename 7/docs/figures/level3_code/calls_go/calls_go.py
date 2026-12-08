"""Level 3: go(), the strict drive used by PARK.  python3 docs/figures/level3_code/calls_go/calls_go.py

Shows (paths from the lab folder 7/): blind/blind_search.py go(), navigate(), recover(), arrived()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, BUS_L, BUS_R = 0.0, -3.6, 3.9
Y = dict(start=0.0, nav=-1.2, ok1=-2.6, rec=-4.0, retry=-5.2, ok2=-6.6, join=-7.65, arr=-8.55, ok3=-10.0,
         end=-11.4)

f.box("start", X0, Y["start"], "go(pose, label)", "used by phase_park(): entrance, then parking",
      kind="good", mono=True)
f.box("nav", X0, Y["nav"], "navigate(*pose)", "no interrupt; see calls_move_to_view", mono=True)
f.diamond("ok1", X0, Y["ok1"], '"succeeded"?')
f.box("rec", X0, Y["rec"], "recover()", "→ calls_recover", mono=True, expand=True)
f.box("retry", X0, Y["retry"], "navigate(*pose)", "one retry", mono=True)
f.diamond("ok2", X0, Y["ok2"], '"succeeded"?')
f.dot("join", X0, Y["join"])
f.box("arr", X0, Y["arr"], "arrived(*pose)", "poll the TF pose for up to 4 s:\nwithin 0.25 m and 0.35 rad",
      mono=True)
f.diamond("ok3", X0, Y["ok3"], "pose\nverified?")
f.box("done", X0, Y["end"], "return measured", "(x, y, yaw) from TF", kind="good", mono=True)
f.box("stop", BUS_R, Y["end"], "raise MissionError", "PARK stops", kind="bad", mono=True)

for a, b, lab in (("start", "nav", None), ("nav", "ok1", None), ("ok1", "rec", "no"), ("rec", "retry", None),
                  ("retry", "ok2", None), ("ok2", "join", "yes"), ("arr", "ok3", None), ("ok3", "done", "yes")):
    f.path([f.port(a, "s"), f.port(b, "n")], lab, arrow=b != "join")
f.path([f.port("join", "s"), f.port("arr", "n")])

# first try worked: skip the recovery (left bus)
f.path([f.port("ok1", "w"), (BUS_L, Y["ok1"]), (BUS_L, Y["join"]), f.port("join", "w")], "yes", at=0,
       offset=(0, 0.18), ha="center")

# failures (right bus)
f.path([f.port("ok2", "e"), (BUS_R, Y["ok2"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([f.port("ok3", "e"), (BUS_R, Y["ok3"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_R, Y["ok2"]), f.port("stop", "n")])

f.save(__file__)
