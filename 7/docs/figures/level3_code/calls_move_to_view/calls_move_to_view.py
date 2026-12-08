"""Level 3: move_to_view() and navigate() in code.  python3 docs/figures/level3_code/calls_move_to_view/calls_move_to_view.py

Shows (paths from the lab folder 7/): blind/blind_search.py move_to_view(), navigate(), rotate_by(),
  recover(), stop_robot()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XR, BUS_R = 0.0, 4.9, 8.0
Y = dict(start=0.0, near=-1.4, nav=-2.95, res=-4.4, rec=-5.85, recok=-7.25, retry=-8.7, end=-10.1)

f.box("start", X0, Y["start"], "move_to_view(goal, label,\n  interrupt=None)", "used by EXPLORE and confirm_entrance",
      kind="good", mono=True)
f.diamond("near", X0, Y["near"], "within 0.15 m\nof the goal?")
f.box("rot", XR, Y["near"], "rotate_by(goal yaw − yaw)", "turn in place (Nav2 Spin)", mono=True, w=4.2)
f.box("rret", XR, Y["nav"], 'return "succeeded"\nor "failed"', kind="data", mono=True, w=4.2)
f.box("nav", X0, Y["nav"], "navigate(goal, interrupt)", "Nav2 NavigateToPose", mono=True)
f.diamond("res", X0, Y["res"], '"succeeded" or\n"interrupted"?')
f.box("rec", X0, Y["rec"], "recover()", "→ calls_recover", mono=True, expand=True)
f.diamond("recok", X0, Y["recok"], "recover()\nreturned True?", mono=True)
f.box("retry", X0, Y["retry"], "navigate(goal, interrupt)", "one retry, label + \" (retry)\"", mono=True)
f.box("ret", X0, Y["end"], "return res", 'phase_explore: "succeeded" → inspected,\n'
      '"interrupted" → next round, else → blacklist', kind="good", mono=True)

# inside navigate()
GX0, GX1, GTOP, GSTEP = -9.0, -3.2, -0.6, 1.3
f.group(GX0, GTOP - 0.55 - 4 * GSTEP, GX1, GTOP, "inside navigate()")
gx = (GX0 + GX1) / 2
for i, (fn, what) in enumerate((("send_goal_async()", 'no reply → "no_answer", refused → "rejected"'),
                                ("poll every 0.1 s", 'interrupt() sees a sign: cancel,\nstop_robot() → "interrupted"'),
                                ("deadline 120 s", 'cancel → "timeout"'),
                                ("result", '"succeeded" or "failed(status)"'))):
    f.box(f"g{i}", gx, GTOP - 0.95 - i * GSTEP, fn, what, mono=True, h=0.85, w=5.4)
    if i:
        f.path([f.port(f"g{i - 1}", "s"), f.port(f"g{i}", "n", dy=0.25)])
f.path([f.port("nav", "w"), (GX1, Y["nav"])], dashed=True, arrow=False)

for a, b, lab in (("start", "near", None), ("near", "nav", "no"), ("nav", "res", None), ("res", "rec", "no"),
                  ("rec", "recok", None), ("recok", "retry", "yes"), ("retry", "ret", None)):
    f.path([f.port(a, "s"), f.port(b, "n")], lab)
f.path([f.port("near", "e"), f.port("rot", "w")], "yes", offset=(0, 0.18), ha="center")
f.path([f.port("rot", "s"), f.port("rret", "n")])

# keep the first result (right bus)
f.path([f.port("res", "e"), (BUS_R, Y["res"])], "yes", offset=(0, 0.18), ha="center", arrow=False)
f.path([f.port("recok", "e"), (BUS_R, Y["recok"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([(BUS_R, Y["res"]), (BUS_R, Y["end"]), f.port("ret", "e")])
f.bus_label(BUS_R, (Y["res"] + Y["end"]) / 2, "no retry", side="right")

f.save(__file__)
