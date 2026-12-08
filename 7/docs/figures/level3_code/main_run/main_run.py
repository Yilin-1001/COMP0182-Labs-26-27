"""Level 3: the entry point main() and run().  python3 docs/figures/level3_code/main_run/main_run.py

Shows (paths from the lab folder 7/): blind/blind_search.py main(), BlindSearch.__init__(), run(),
  wait_ready(), robot_pose(), stop_robot(), save_result(); scripts/spawn.py read_record()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, BUS_R = 0.0, 4.6
Y = dict(main=0.0, init=-1.25, spin=-2.6, ready=-4.15, pose=-5.35, explore=-6.6, park=-7.85,
         done=-9.35, save=-10.75)
F = "blind_search.py"

f.box("main", X0, Y["main"], "main()", "make blind", kind="good", mono=True)
f.box("init", X0, Y["init"], "BlindSearch(cfg)",
      "load target_fruit and the marker key,\nsubscribe to topics, create Nav2 clients", mono=True, tag=F)
f.box("spin", X0, Y["spin"], "executor.spin() thread", "callbacks run in the background\n→ threads",
      mono=True, expand=True)
f.group(-3.1, Y["park"] - 0.75, 3.1, Y["ready"] + 0.85, "inside run()")
f.box("ready", X0, Y["ready"], "wait_ready()", "map, costmap, TF, camera, Nav2", mono=True)
f.box("pose", X0, Y["pose"], "robot_pose()", "result: start_pose (+ sim_spawn)", mono=True)
f.box("explore", X0, Y["explore"], "phase_explore()", "→ calls_explore", mono=True, expand=True)
f.box("park", X0, Y["park"], "phase_park()", "→ calls_park", mono=True, expand=True)
f.box("done", X0, Y["done"], "MISSION COMPLETE", "status = complete", kind="good")
f.box("stop", BUS_R, Y["done"], "stop_robot()", "status = stopped", kind="bad", mono=True)
f.box("save", BUS_R / 2, Y["save"], "save_result()", "blind/results/blind_*.json", mono=True)

for a, b in (("main", "init"), ("init", "spin"), ("spin", "ready"), ("ready", "pose"), ("pose", "explore"),
             ("explore", "park"), ("park", "done")):
    f.path([f.port(a, "s"), f.port(b, "n")])

# any MissionError, TF error or Ctrl-C (right bus)
for name in ("ready", "explore", "park"):
    f.path([f.port(name, "e"), (BUS_R, Y[name])], "raises" if name == "ready" else None,
           offset=(0, 0.18), ha="center", arrow=False, dashed=True)
f.path([(BUS_R, Y["ready"]), f.port("stop", "n")], dashed=True)
f.bus_label(BUS_R, (Y["ready"] + Y["park"]) / 2, "MissionError, TF error or Ctrl-C", side="right")

ym = (Y["done"] + Y["save"]) / 2
xs = f.nodes["save"][0]
f.path([f.port("done", "s"), (X0, ym), (xs, ym), f.port("save", "n")], "always (finally)", at=2,
       offset=(0.12, 0.0))
f.path([f.port("stop", "s"), (BUS_R, ym), (xs, ym)], arrow=False)

f.save(__file__)
