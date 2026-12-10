"""Frozen test and validation sets, scenario H, solvability witnesses and the training
sampler (SPEC §3.2, §3.3, §5.5; PLAN step 4).

    python3 -m marl_swap.benchmark generate [--workers 20]   # test_S*.json, val_S*.json
    python3 -m marl_swap.benchmark search-h [--workers 20]   # scenario_h.json

Tasks are identified by task_key: the robots' (start, goal) pairs without their names, so
a relabelled copy of a frozen task is excluded too. Generation is deterministic for a seed;
the witnesses are too (no timings are stored).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from marl_swap.adg import plan_moves
from marl_swap.baselines import CbsPlanner, RulePolicy, edge_blocking_low_level
from marl_swap.env_2d import Env2D
from marl_swap.geometry import EPS
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.model import Cell, DelayEvent, Move, Scenario, Status
from marl_swap.runner import SPEC_VERSION, run_online
from marl_swap.validity import nominal_check, plan_violation

DATA_DIR = Path(__file__).resolve().parent / "data"
NAMES = ("A", "B", "C")
SUBSETS = ("S1", "S2", "S3")
TEST_COUNT, VAL_COUNT = 100, 50
SEEDS = {"S1": 1821, "S2": 1822, "S3": 1823, "VAL-S1": 2821, "VAL-S2": 2822, "VAL-S3": 2823}
H_SEED = 1830
YAWS = (0, 90, 180, 270)
DELAY_STEPS = (3, 12)                 # first and last trigger step
DELTA_K = (3, 5, 8)
CBS_BUDGET, WITNESS_BUDGET = 10_000, 200_000
H_ROOMS = {"A": ("B1", "F1"), "B": ("F1", "B1"), "C": ("B3", "F3")}
H_DELTA_K = (5, 8)
H_PROGRESS = (0.1, 0.25, 0.5)
H_TIMING_RUNS = 5                     # continuous-time checks with varied robot timing
TRAINING_MIX = (("S1", 0.3), ("S2", 0.3), ("S3", 0.3), ("H", 0.1))


# ------------------------------------------------------------------ tasks
def task_key(starts: dict[str, Cell], goals: dict[str, Cell]) -> str:
    pairs = sorted((list(starts[n]), list(goals[n])) for n in starts)
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:16]


def spread(grid: ArenaGrid, cells) -> bool:
    """Distinct cells, centres pairwise at least min_sep apart (SPEC §3.1)."""
    cells = list(cells)
    return len(set(cells)) == len(cells) and all(
        math.dist(grid.center(a), grid.center(b)) >= grid.meta.min_sep - EPS
        for a, b in itertools.combinations(cells, 2))


def _sample_cells(grid: ArenaGrid, rng: random.Random, pools: list[list[Cell]]) -> list[Cell]:
    while True:
        cells = [rng.choice(pool) for pool in pools]
        if spread(grid, cells):
            return cells


def make_task(grid: ArenaGrid, kind: str, rng: random.Random) -> tuple[dict, dict]:
    """Starts and goals of one S1 / S2 / S3 / H-type task."""
    everywhere = sorted(grid.cells)
    if kind == "H":
        starts = dict(zip(NAMES, _sample_cells(grid, rng, [sorted(grid.rooms[H_ROOMS[n][0]]) for n in NAMES])))
        goals = dict(zip(NAMES, _sample_cells(grid, rng, [sorted(grid.rooms[H_ROOMS[n][1]]) for n in NAMES])))
        return starts, goals
    if kind == "S3":
        rooms = rng.sample(sorted(grid.rooms), 3)
        cells = _sample_cells(grid, rng, [sorted(grid.rooms[r]) for r in rooms])
    else:
        cells = _sample_cells(grid, rng, [everywhere] * 3)
    starts = dict(zip(NAMES, cells))
    if kind == "S1":                       # two swap, the third ends where it started
        stay = rng.choice(NAMES)
        a, b = (n for n in NAMES if n != stay)
        goals = {stay: starts[stay], a: starts[b], b: starts[a]}
    else:                                  # A -> s_B, B -> s_C, C -> s_A
        goals = {"A": starts["B"], "B": starts["C"], "C": starts["A"]}
    return starts, goals


def sample_delays(rng: random.Random, movers: list[str]) -> tuple[DelayEvent, ...]:
    """1-2 single-robot slowdowns on robots that have somewhere to go (SPEC §3.2)."""
    robots = rng.sample(sorted(movers), min(rng.choice((1, 2)), len(movers)))
    return tuple(DelayEvent(r, rng.randint(*DELAY_STEPS), rng.choice(DELTA_K)) for r in sorted(robots))


def make_scenario(grid: ArenaGrid, kind: str, rng: random.Random, id_: str, subset: str,
                  seed: int, with_delays: bool = True) -> Scenario:
    starts, goals = make_task(grid, kind, rng)
    yaw = {n: rng.choice(YAWS) for n in NAMES}
    delays = sample_delays(rng, [n for n in NAMES if starts[n] != goals[n]]) if with_delays else ()
    return Scenario(id_, subset, seed, starts, goals, yaw, delays)


def generate_subset(grid: ArenaGrid, subset: str, count: int, seed: int,
                    exclude: frozenset[str] | set[str] = frozenset()) -> list[Scenario]:
    """`count` distinct tasks of the subset's kind (the part after "VAL-"), none in `exclude`."""
    kind = subset.split("-")[-1]
    rng, seen, out = random.Random(seed), set(exclude), []
    while len(out) < count:
        scenario = make_scenario(grid, kind, rng, f"{subset}-{len(out):04d}", subset, seed)
        key = task_key(scenario.starts, scenario.goals)
        if key not in seen:
            seen.add(key)
            out.append(scenario)
    return out


class TrainingSampler:
    """SPEC §5.5: S1/S2/S3/H-type at 30/30/30/10 %, delays with probability 0.5, frozen
    tasks (test, validation, H) excluded by task_key."""

    def __init__(self, grid: ArenaGrid, exclude: set[str], seed: int, delay_probability: float = 0.5):
        self.grid, self.exclude, self.rng = grid, frozenset(exclude), random.Random(seed)
        self.delay_probability, self.count = delay_probability, 0

    def sample(self) -> Scenario:
        kinds, weights = zip(*TRAINING_MIX)
        kind = self.rng.choices(kinds, weights)[0]
        while True:
            scenario = make_scenario(self.grid, kind, self.rng, f"TRAIN-{self.count}", f"TRAIN-{kind}", 0,
                                     with_delays=self.rng.random() < self.delay_probability)
            if task_key(scenario.starts, scenario.goals) not in self.exclude:
                self.count += 1
                return scenario


# ------------------------------------------------------------------ witnesses
def _summary(source: str, paths: dict[str, list[Cell]]) -> dict:
    arrival = {}
    for name, path in paths.items():
        t = len(path) - 1
        while t > 0 and path[t - 1] == path[-1]:
            t -= 1
        arrival[name] = t
    return {"source": source, "makespan": max(arrival.values()), "soc": sum(arrival.values()),
            "paths": {n: [list(c) for c in p] for n, p in sorted(paths.items())}}


def _valid_plan(grid: ArenaGrid, scenario: Scenario, paths) -> bool:
    return (isinstance(paths, dict) and all(paths[n][0] == scenario.starts[n] and paths[n][-1] == scenario.goals[n]
                                            for n in NAMES)
            and plan_violation(grid, paths) is None)


def executed_paths(log, starts: dict[str, Cell], ticks: int) -> dict[str, list[Cell]]:
    """Each robot's cell after every tick of an undelayed run (every move ends in its tick)."""
    cells = dict(starts)
    paths = {n: [c] for n, c in starts.items()}
    arrivals = {}
    for event in log.of_type("arrive"):
        arrivals.setdefault(int(event["t"]), []).append(event)
    for t in range(ticks):
        for event in arrivals.get(t, ()):
            cells[event["robot"]] = tuple(event["data"]["cell"])
        for n in paths:
            paths[n].append(cells[n])
    return paths


def prioritized_plan(grid: ArenaGrid, starts: dict[str, Cell], goals: dict[str, Cell]):
    """Witness search only: plan the robots one by one with Lab 8's space-time A*, keeping
    each away from the cells within min_sep of every earlier robot's position (now and one
    step before), for all six priority orders. A plan counts only if plan_violation passes."""
    from exercises.supplied.constraints import VertexConstraint

    low_level, costmap = edge_blocking_low_level(grid), grid.to_lab8_costmap()
    cells = sorted(grid.cells)
    limit = grid.meta.min_sep - EPS
    near = {c: [d for d in cells if math.dist(grid.center(c), grid.center(d)) < limit] for c in cells}
    for order in itertools.permutations(sorted(starts)):
        paths: dict[str, list[Cell]] = {}
        for name in order:
            horizon = max((len(p) for p in paths.values()), default=0) + len(cells)
            forbidden = set()
            for path in paths.values():
                for t in range(1, horizon):
                    for cell in {path[min(t, len(path) - 1)], path[min(t - 1, len(path) - 1)]}:
                        forbidden.update((c, t) for c in near[cell])
            path = low_level(nav2_cost_map=costmap, start_point=starts[name], goal_point=goals[name],
                             vertex_constraints=tuple(VertexConstraint(c, t) for c, t in sorted(forbidden)))
            if not path:
                break
            paths[name] = [tuple(c) for c in path]
        else:
            if plan_violation(grid, paths) is None:
                return paths
    return None


def find_witness(grid: ArenaGrid, scenario: Scenario, big_budget: int = WITNESS_BUDGET) -> dict:
    """SPEC §3.2: a schedule that passes the independent validator, from (in this order) the
    baseline CBS budget, the rule policy, prioritized planning, then CBS with `big_budget`
    expansions; otherwise "unknown". `cbs_10k` records what the baseline budget gave."""
    starts, goals = scenario.starts, scenario.goals
    first = CbsPlanner(CBS_BUDGET).plan(grid, starts, goals)
    outcome = "solved" if isinstance(first, dict) else ("infeasible" if first is None else "exhausted")
    if _valid_plan(grid, scenario, first):
        return {**_summary("cbs-10k", first), "cbs_10k": outcome}
    log = run_online(grid, scenario, RulePolicy(), "rule", use_delays=False)
    if log.metrics["success"]:
        paths = executed_paths(log, starts, log.metrics["ticks"])
        if _valid_plan(grid, scenario, paths):
            return {**_summary("rule", paths), "cbs_10k": outcome}
    paths = prioritized_plan(grid, starts, goals)
    if _valid_plan(grid, scenario, paths):
        return {**_summary("prioritized", paths), "cbs_10k": outcome}
    if outcome == "exhausted" and big_budget > CBS_BUDGET:
        paths = CbsPlanner(big_budget).plan(grid, starts, goals)
        if _valid_plan(grid, scenario, paths):
            return {**_summary(f"cbs-{big_budget // 1000}k", paths), "cbs_10k": outcome}
    return {"source": "unknown", "cbs_10k": outcome}


def check_witness(grid: ArenaGrid, scenario: Scenario) -> bool:
    w = scenario.witness or {}
    if w.get("source") in (None, "unknown"):
        return False
    paths = {n: [tuple(c) for c in p] for n, p in w["paths"].items()}
    return _valid_plan(grid, scenario, paths) and _summary(w["source"], paths)["soc"] == w["soc"]


# ------------------------------------------------------------------ scenario H
def _static_legal(grid: ArenaGrid, states, name: str, move: Move) -> bool:
    """The move is valid in the synchronous model (SPEC §4.1): every other robot already
    at the end of its committed edge."""
    def at(n):
        s = states[n]
        return s.committed.target if s.committed is not None else s.cell
    cur = {n: (move.source if n == name else at(n)) for n in states}
    nxt = {n: (move.target if n == name else at(n)) for n in states}
    return nominal_check(grid, cur, nxt) is None


def plan_following_run(grid: ArenaGrid, scenario: Scenario, paths: dict[str, list[Cell]]) -> dict:
    """SPEC §3.3 pre-validation driver: each idle robot requests its next planned move, not
    before its planned start step, one request at a time (A, B, C); only the executor keeps
    them apart. Returns what happened in A's delay window."""
    env = Env2D(grid, scenario, use_delays=True)
    env.require_parked = True
    moves, nxt, b_blocked = plan_moves(paths), {n: 0 for n in NAMES}, []
    for name in NAMES:
        if not moves[name]:
            env.park(name)
    while not env.done:
        for name in NAMES:
            state = env.states[name]
            if state.status is not Status.IDLE or nxt[name] >= len(moves[name]):
                continue
            node = moves[name][nxt[name]]
            if env.t < node.step - 1:
                continue
            legal = _static_legal(grid, env.states, name, node.move)
            result = env.submit({name: node.move})
            if result.accepted:
                nxt[name] += 1
            elif name == "B" and legal and "'A'" in (result.reason or ""):
                b_blocked.append({"t": env.t, "move": [list(node.move.source), list(node.move.target)],
                                  "reason": result.reason})
        info = env.tick()
        for name in info.arrived:
            if nxt[name] >= len(moves[name]):
                env.park(name)
    log, m = env.log, env.metrics()
    on = [e for e in log.of_type("delay_on") if e["robot"] == "A"]
    off = [e for e in log.of_type("delay_off") if e["robot"] == "A"]
    window = [on[0]["t"], off[0]["t"]] if on and off else None
    inside = (lambda t: window[0] <= t <= window[1]) if window else (lambda t: False)
    return {
        "metrics": m, "window": window, "delay_edge": on[0]["data"]["edge"] if on else None,
        "b_blocked": [b for b in b_blocked if inside(b["t"])],
        "c_edges": [e["data"]["cell"] for e in log.of_type("arrive") if e["robot"] == "C" and inside(e["t"])],
    }


def h_accepts(ref: dict, edge) -> bool:
    """SPEC §3.3: A stalls on the door edge, B has a statically legal request blocked
    because A has not cleared, C finishes an independent edge in the window, all arrive
    without a violation."""
    m = ref["metrics"]
    return (ref["window"] is not None and ref["delay_edge"] == [list(edge[0]), list(edge[1])]
            and bool(ref["b_blocked"]) and bool(ref["c_edges"])
            and m["success"] and m["violations"] == 0)


def kinematic_check(grid: ArenaGrid, scenario: Scenario, paths: dict[str, list[Cell]],
                    runs: int = H_TIMING_RUNS, seed: int = H_SEED) -> dict:
    """The same pattern under Gazebo's delay model (SPEC §6.5: A keeps moving at 20 % speed
    for delta_k x T_step) and continuous time: the ROS executor's Controller with fixed
    requests drives the kinematic stand-in, nominal timing plus runs-1 random variants.
    min_blocked counts B's requests the executor turned down because of A in the window."""
    from marl_swap.kinematic import KinematicWorld, simulate, timing_variants
    from marl_swap.ros2_executor import Controller, FollowDispatch

    edge = [list(c) for c in scenario.delays[0].edge]
    blocked_counts, c_counts = [], []
    for speed, turn in timing_variants(NAMES, runs, seed):
        c = simulate(Controller(grid, scenario, FollowDispatch(grid, paths)),
                     KinematicWorld(grid, scenario, speed, turn))
        m = c.metrics()
        on, off = c.log.of_type("delay_on"), c.log.of_type("delay_off")
        if not (m["success"] and m["violations"] == 0 and m["contacts"] == 0 and len(on) == 1 and off
                and on[0]["data"]["edge"] == edge):
            return {"passed": False}
        window = (on[0]["t"], off[0]["t"])
        blocked_counts.append(sum(1 for e in c.log.of_type("block") if e["robot"] == "B"
                                  and "'A'" in e["data"]["reason"] and window[0] <= e["t"] <= window[1]))
        c_counts.append(sum(1 for e in c.log.of_type("arrive") if e["robot"] == "C"
                            and window[0] <= e["t"] <= window[1]))
    passed = min(blocked_counts) > 0 and min(c_counts) > 0
    return {"passed": passed, "runs": runs, "min_blocked": min(blocked_counts), "min_c_edges": min(c_counts)}


def _first_yaw(path: list[Cell]) -> int:
    for u, v in zip(path, path[1:]):
        if u != v:
            return {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}[(v[0] - u[0], v[1] - u[1])]
    return 0


def _h_candidate(args) -> dict | None:
    grid, index, starts, goals = args
    paths = CbsPlanner(CBS_BUDGET).plan(grid, starts, goals)
    if not isinstance(paths, dict) or plan_violation(grid, paths) is not None:
        return None
    doors = grid.doorways["B1"] | grid.doorways["F1"]
    yaw = {n: _first_yaw(paths[n]) for n in NAMES}
    witness = {k: v for k, v in _summary("cbs-10k", paths).items() if k != "paths"}
    best = None
    for node in plan_moves(paths)["A"]:
        if node.move.source not in doors and node.move.target not in doors:
            continue
        edge = (node.move.source, node.move.target)
        for delta_k, progress in itertools.product(H_DELTA_K, H_PROGRESS):
            delay = DelayEvent("A", 0, delta_k, progress, edge)
            scenario = Scenario("H", "H", H_SEED, starts, goals, yaw, (delay,), witness)
            ref = plan_following_run(grid, scenario, paths)
            if not h_accepts(ref, edge):
                continue
            timing = kinematic_check(grid, scenario, paths)
            if timing["passed"] and (best is None or timing["min_blocked"] > best["timing"]["min_blocked"]):
                best = {"index": index, "scenario": scenario, "paths": paths, "reference": ref, "timing": timing}
    return best


def search_scenario_h(grid: ArenaGrid, seed: int = H_SEED, candidates: int = 200, workers: int = 1) -> dict:
    """Sample H-type tasks and keep those whose CBS plan passes the pre-validation for some
    door edge of A, delta_k and progress, in the 2D model and under varied continuous-time
    timing (kinematic_check); freeze the one where B is blocked most often in its worst run."""
    rng = random.Random(seed)
    tasks = [(grid, i, *make_task(grid, "H", rng)) for i in range(candidates)]
    with Pool(workers) as pool:
        found = [r for r in pool.imap(_h_candidate, tasks) if r is not None]
    if not found:
        raise RuntimeError(f"no scenario H among {candidates} candidates")
    best = min(found, key=lambda r: (-r["timing"]["min_blocked"], -r["timing"]["min_c_edges"],
                                     r["scenario"].witness["makespan"], r["index"]))
    scenario, ref = best["scenario"], best["reference"]
    return {
        "map_sha256": grid.meta.map_sha256, "spec_version": SPEC_VERSION,
        "search": {"seed": seed, "candidates": candidates, "accepted": len(found)},
        "timing_check": best["timing"],
        "scenario": scenario.to_dict(),
        "reference": {"paths": {n: [list(c) for c in p] for n, p in sorted(best["paths"].items())},
                      "window": ref["window"], "b_blocked": ref["b_blocked"], "c_edges": ref["c_edges"],
                      "makespan_exec": ref["metrics"]["makespan_exec"], "soc_exec": ref["metrics"]["soc_exec"],
                      "min_sep_m": ref["metrics"]["min_sep_m"]},
    }


# ------------------------------------------------------------------ files
def subset_path(subset: str, data_dir: Path = DATA_DIR) -> Path:
    prefix, kind = ("val", subset[4:]) if subset.startswith("VAL-") else ("test", subset)
    return data_dir / f"{prefix}_{kind}.json"


def write_subset(path: Path, grid: ArenaGrid, subset: str, seed: int, scenarios: list[Scenario]) -> dict:
    sources = Counter(s.witness["source"] for s in scenarios if s.witness)
    baseline = Counter(s.witness["cbs_10k"] for s in scenarios if s.witness)
    data = {"subset": subset, "seed": seed, "map_sha256": grid.meta.map_sha256,
            "spec_version": SPEC_VERSION, "count": len(scenarios),
            "witness_sources": dict(sorted(sources.items())), "cbs_10k": dict(sorted(baseline.items())),
            "scenarios": [s.to_dict() for s in scenarios]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return data


def load_subset(path: Path) -> list[Scenario]:
    return [Scenario.from_dict(s) for s in json.loads(path.read_text())["scenarios"]]


def frozen_keys(data_dir: Path = DATA_DIR) -> set[str]:
    """task_key of every frozen task: test and validation sets and scenario H."""
    keys = set()
    for path in sorted(data_dir.glob("test_S*.json")) + sorted(data_dir.glob("val_S*.json")):
        keys.update(task_key(s.starts, s.goals) for s in load_subset(path))
    h = data_dir / "scenario_h.json"
    if h.exists():
        s = Scenario.from_dict(json.loads(h.read_text())["scenario"])
        keys.add(task_key(s.starts, s.goals))
    return keys


def _with_witness(args) -> Scenario:
    grid, scenario = args
    return Scenario(scenario.id, scenario.subset, scenario.seed, scenario.starts, scenario.goals,
                    scenario.yaw_deg, scenario.delays, find_witness(grid, scenario))


def generate_all(grid: ArenaGrid, workers: int, data_dir: Path = DATA_DIR) -> dict:
    sets, taken = {}, set()
    for subset in SUBSETS:
        sets[subset] = generate_subset(grid, subset, TEST_COUNT, SEEDS[subset], taken)
        taken.update(task_key(s.starts, s.goals) for s in sets[subset])
    for subset in SUBSETS:
        name = f"VAL-{subset}"
        sets[name] = generate_subset(grid, name, VAL_COUNT, SEEDS[name], taken)
        taken.update(task_key(s.starts, s.goals) for s in sets[name])
    summary = {}
    with Pool(workers) as pool:
        for name, scenarios in sets.items():
            done = list(pool.imap(_with_witness, [(grid, s) for s in scenarios]))
            data = write_subset(subset_path(name, data_dir), grid, name, SEEDS[name], done)
            summary[name] = {"witness_sources": data["witness_sources"], "cbs_10k": data["cbs_10k"]}
            print(name, summary[name], flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Challenge 2 frozen benchmark (PLAN step 4)")
    parser.add_argument("command", choices=("generate", "search-h"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=200)
    parser.add_argument("--grid", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    grid = ArenaGrid.load(args.grid)
    if args.command == "generate":
        summary = generate_all(grid, args.workers)
        unknown = sum(s["witness_sources"].get("unknown", 0) for s in summary.values())
        print(f"unknown (no witness): {unknown}")
    else:
        record = search_scenario_h(grid, candidates=args.candidates, workers=args.workers)
        path = DATA_DIR / "scenario_h.json"
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps({k: record[k] for k in ("search", "scenario")}, indent=1))
        print("reference:", {k: v for k, v in record["reference"].items() if k != "paths"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
