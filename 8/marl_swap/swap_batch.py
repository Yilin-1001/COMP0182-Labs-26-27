"""Reproducible two- and three-robot CBS trials. Default world is offline."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from multiprocessing import Pool
from contextlib import nullcontext

from marl_swap import ros2_executor as rx
from marl_swap.kinematic import KinematicWorld, simulate


def sample(grid, seed, per_size):
    rng = random.Random(seed)
    cells = sorted(grid.cells)
    cases = []
    for i in range(per_size):
        for names in ("AB", "ABC"):
            for _ in range(1000):
                points = rng.sample(cells, len(names))
                if all(math.dist(grid.center(a), grid.center(b)) >= grid.meta.min_sep + rx.LOCALISATION_MARGIN_M
                       for a, b in itertools.combinations(points, 2)):
                    break
            else:
                raise ValueError("Cannot sample sufficiently separated starts")
            cases.append(rx.Scenario(f"swap{len(names)}-{i+1:03}", "random", seed,
                                     dict(zip(names, points)), dict(zip(names, points[1:] + points[:1])),
                                     {n: rng.randrange(-180, 180) for n in names}))
    return cases


def offline(scenario, folder):
    grid = rx.ArenaGrid.load(rx.DEFAULT_OUT)
    dispatch, plan = rx.make_dispatch(grid, scenario, "cbs_adg")
    if not plan["nominal_valid"]:
        raise RuntimeError("Invalid CBS path")
    controller = rx.Controller(grid, scenario, dispatch, use_delays=False)
    simulate(controller, KinematicWorld(grid, scenario))
    controller.log.meta.update(platform="kinematic", method="cbs_adg", scenario=scenario.id)
    rx.write_result(controller.log, plan, controller, folder/"result.json")
    return controller.log.metrics


def gazebo(scenario, folder, domain):
    cmd = [sys.executable, "-Bu", "-m", "marl_swap.gazebo_run", "--domain", str(domain),
           "--sensor-replay", "--scenario", str(folder/"scenario.json"), "--out-dir", str(folder/"sim")]
    with (folder/"launch.log").open("w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    result = folder/"sim/result.json"
    if not result.exists():
        raise RuntimeError(f"Gazebo exited {rc} before result, see launch.log")
    metrics = json.loads(result.read_text())["metrics"]
    if metrics["success"] and (rc or not metrics["truth_audit_complete"] or not metrics["truth_goals_ok"]
                               or metrics["contacts"] or metrics["violations"]):
        metrics.update(success=False, failure="gazebo_verification")
    return metrics


def _one(job):
    s, folder, trial = job
    print(f"{s.id}  {s.starts}", flush=True)
    try:
        metrics = trial(s, folder)
    except RuntimeError as error:
        metrics = {"success": False, "failure": str(error)}
    print(f"{s.id}  {metrics['success']}  {metrics.get('failure') or ''}", flush=True)
    return dict(id=s.id, starts=s.starts, yaw_deg=s.yaw_deg, **metrics)


def run_batch(seed, per_size, out, trial, platform="kinematic", workers=1):
    cases = sample(rx.ArenaGrid.load(rx.DEFAULT_OUT), seed, per_size)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for s in cases:
        folder = out/s.id
        folder.mkdir()
        (folder/"scenario.json").write_text(json.dumps({"scenario": s.to_dict()}, indent=2))
    jobs = [(s, out/s.id, trial) for s in cases]
    with Pool(workers) if workers > 1 else nullcontext() as pool:
        for row in (pool.imap_unordered if pool else map)(_one, jobs):
            rows.append(row)
            rows.sort(key=lambda r: r["id"])
            summary = dict(platform=platform, seed=seed, requested=len(cases), completed=len(rows),
                           successes=sum(r["success"] for r in rows), rows=rows)
            (out/"summary.json").write_text(json.dumps(summary, indent=2))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=82)
    parser.add_argument("--per-size", type=int, default=1, help="number of trials per robot count")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="parallel offline trials only")
    parser.add_argument("--gazebo", action="store_true", help="start local Gazebo simulations with automatic AMCL seeds")
    parser.add_argument("--domain", type=int, choices=range(102), metavar="0..101")
    args = parser.parse_args(argv)
    if args.per_size < 1 or args.gazebo != (args.domain is not None):
        parser.error("Use a positive --per-size. Set --domain only together with --gazebo.")
    if args.workers < 1 or (args.gazebo and args.workers != 1):
        parser.error("Use positive workers. Gazebo requires one worker per batch.")
    trial = offline
    if args.gazebo:
        from functools import partial
        trial = partial(gazebo, domain=args.domain)
    rows = run_batch(args.seed, args.per_size, args.out_dir, trial, "gazebo" if args.gazebo else "kinematic", args.workers)
    return int(not all(row["success"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
