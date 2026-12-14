"""Repeat only frozen 10k-exhausted cases, with no CBS wall-time limit.

From 8/: python3 -m marl_swap.cbs_budget --workers 8
Each completed JSON contains the plan and both ADG replays. Rerun to resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from multiprocessing import Pool
from pathlib import Path
from unittest.mock import patch

from exercises import cbs
from marl_swap import benchmark as bm
from marl_swap.baselines import CbsPlanner, Exhausted
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.runner import _git_commit, run_cbs_adg
from marl_swap.validity import plan_violation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/challenge2/cbs_200k"
BUDGET = 200_000
CHECKPOINTS = (10_000, 25_000, 50_000, 100_000, BUDGET)
RESERVE_MIB = 5 * 1024


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def available_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("Missing MemAvailable")


def peak_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


def fingerprint(grid, scenario):
    inputs = [grid.meta.map_sha256, scenario.to_dict(), BUDGET]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def measure(grid, scenario, planner, rss_limit, progress=None):
    # CBS.plan calls detect_conflict exactly once per popped high-level node.
    # At the next call the previous node's child replans have also finished.
    detect = cbs.detect_conflict
    count = 0
    marks = []
    start = time.perf_counter()

    def record(n):
        marks.append(dict(expansions=n, seconds=round(time.perf_counter() - start, 6),
                          peak_mib=peak_mib()))

    def counted(*args, **kwargs):
        nonlocal count
        if count in CHECKPOINTS:
            record(count)
        if count % 512 == 0:
            if peak_mib() >= rss_limit or available_mib() < RESERVE_MIB:
                raise MemoryError(f"{scenario.id} at {count} nodes, retry with fewer workers")
            if progress and count % 4096 == 0:
                save(progress, dict(expansions=count, elapsed_s=round(time.perf_counter()-start, 2),
                                    peak_mib=peak_mib()))
        count += 1
        return detect(*args, **kwargs)

    with patch.object(cbs, "detect_conflict", counted):
        paths = planner.plan(grid, scenario.starts, scenario.goals)
    record(count)
    if isinstance(paths, Exhausted) and count != planner.max_expansions:
        raise RuntimeError("CBS expansion counter mismatch")
    return paths, marks


def run_one(args):
    scenario, commit, out, rss_limit = args
    grid = ArenaGrid.load(DEFAULT_OUT)
    planner = CbsPlanner(BUDGET)
    progress = out / "running" / f"{scenario.id}.json"
    try:
        paths, marks = measure(grid, scenario, planner, rss_limit, progress)
    except MemoryError as exc:
        return scenario.id, "memory_guard", str(exc)
    finally:
        progress.unlink(missing_ok=True)
    if isinstance(paths, dict):
        if (set(paths) != set(scenario.starts) or
                any(p[0] != scenario.starts[n] or p[-1] != scenario.goals[n] for n, p in paths.items())
                or plan_violation(grid, paths) is not None):
            raise ValueError(f"Invalid plan for {scenario.id}")
        status = "solved"
    else:
        status = "exhausted" if isinstance(paths, Exhausted) else "infeasible"
    result = dict(id=scenario.id, git_commit=commit, fingerprint=fingerprint(grid, scenario),
                  map_sha256=grid.meta.map_sha256, budget=BUDGET, time_limit_s=None,
                  status=status, planning_ms=planner.last_planning_ms, checkpoints=marks,
                  paths=paths if status == "solved" else None, episodes={})
    if status == "solved":
        for delay in (False, True):
            log = run_cbs_adg(grid, scenario, delay, planner, paths)
            log.meta.update(subset=scenario.subset, git_commit=commit, max_expansions=BUDGET)
            result["episodes"][log.meta["variant"]] = log.to_dict()
    save(out / "tasks" / f"{scenario.id}.json", result)
    return scenario.id, status, marks[-1]


def frozen(grid):
    cases = []
    for subset in bm.SUBSETS:
        path = bm.subset_path(subset)
        if json.loads(path.read_text())["map_sha256"] != grid.meta.map_sha256:
            raise ValueError(f"Grid mismatch in {path}")
        cases.extend(bm.load_subset(path))
    if len({s.id for s in cases}) != 300:
        raise ValueError("Expected 300 distinct frozen test IDs")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rss-mib", type=int, default=2560)
    args = parser.parse_args()
    for sub in ("tasks", "running"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    grid = ArenaGrid.load(DEFAULT_OUT)
    hard = {s.id: s for s in frozen(grid) if s.witness["cbs_10k"] == "exhausted"}
    baseline = ROOT / "results/challenge2/three_way_2d/records.json"
    times = {}
    if baseline.exists():
        rows = json.loads(baseline.read_text())
        times = {x["id"]: x["planning_ms"] for x in rows if x["method"] == "cbs_adg"
                 and x["variant"] == "no_delay" and x["failure"] == "cbs_exhausted"}
        if times.keys() != hard.keys():
            raise ValueError("Frozen tasks disagree with baseline IDs")
    commit, jobs = _git_commit(), []
    for sid, scenario in hard.items():
        dest = OUT / "tasks" / f"{sid}.json"
        if dest.exists():
            if json.loads(dest.read_text())["fingerprint"] != fingerprint(grid, scenario):
                raise ValueError(f"Stale result {dest}")
            continue
        jobs.append((scenario, commit, OUT, args.rss_mib))
    jobs.sort(key=lambda job: -times.get(job[0].id, 0))
    print(f"{len(hard)} hard tasks, {len(jobs)} pending, {args.workers} workers, "
          f"{BUDGET} nodes, no planning timeout", flush=True)
    if not jobs:
        return
    failed = []
    start = time.monotonic()
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for i, (sid, status, stats) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"{i}/{len(jobs)} +{time.monotonic()-start:.1f}s {sid} {status} {stats}", flush=True)
            if status == "memory_guard":
                failed.append(sid)
    if failed:
        raise SystemExit(f"Memory guard, rerun to resume: {failed}")


if __name__ == "__main__":
    main()
