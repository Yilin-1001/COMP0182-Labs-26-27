"""Run one 2D episode with a method and collect SPEC §7.2 metrics into the event log.

    python3 -m marl_swap.runner --scenario scenario.json --method cbs_adg|rule
                                [--no-delays] [--out results/challenge2/<run>/<id>.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from marl_swap.adg import Adg, AdgCycle
from marl_swap.baselines import CbsPlanner, Exhausted, OnlinePolicy, RulePolicy
from marl_swap.env_2d import Env2D
from marl_swap.eventlog import EventLog
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.model import Scenario, Status
from marl_swap.validity import plan_violation, valid_joint_actions


SPEC_VERSION = "1.8"


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def _meta(log: EventLog, grid: ArenaGrid, scenario: Scenario, method: str, use_delays: bool) -> None:
    log.meta.update(method=method, scenario=scenario.id,
                    variant="delay" if use_delays and scenario.delays else "no_delay",
                    map_sha256=grid.meta.map_sha256, spec_version=SPEC_VERSION)


def _nominal(paths) -> dict:
    """Lab 8 sum_of_costs: each robot's last arrival at its goal, parked padding excluded."""
    arrival = {}
    for name, path in paths.items():
        t = len(path) - 1
        while t > 0 and path[t - 1] == path[-1]:
            t -= 1
        arrival[name] = t
    return {"makespan_nominal": max(arrival.values()), "soc_nominal": sum(arrival.values())}


def run_cbs_adg(grid: ArenaGrid, scenario: Scenario, use_delays: bool = True,
                planner: CbsPlanner | None = None, paths=None) -> EventLog:
    """Plan once with CBS (or use the given paths), then dispatch the ADG's ready moves
    through the executor every tick, never replanning (SPEC §4.3)."""
    planner = planner or CbsPlanner()
    if paths is None:
        paths = planner.plan(grid, scenario.starts, scenario.goals)
    env = Env2D(grid, scenario, use_delays)
    env.require_parked = True        # a robot passing its goal mid-plan has not arrived
    log = env.log
    _meta(log, grid, scenario, "cbs_adg", use_delays)
    log.metrics["planning_ms"] = planner.last_planning_ms
    if isinstance(paths, Exhausted) or paths is None:
        failure = "cbs_exhausted" if isinstance(paths, Exhausted) else "cbs_infeasible"
        log.metrics.update(success=False, failure=failure)
        return log
    checked = plan_violation(grid, paths)
    log.metrics["nominal_valid"] = checked is None
    log.metrics.update(_nominal(paths))
    try:
        adg = Adg.from_paths(grid, paths)
    except AdgCycle as error:
        log.metrics.update(success=False, failure="adg_cycle", detail=str(error))
        return log
    done, running = set(), {}
    for name in scenario.starts:                 # a robot without moves has no ADG node
        if not adg.by_robot.get(name):
            env.park(name)
    while not env.done:
        free = {r for r, s in env.states.items() if r not in running and s.status is Status.IDLE}
        batch = {n.robot: n for n in adg.dispatchable(done, free)}
        if batch:
            result = env.submit({r: n.move for r, n in batch.items()})
            if not result.accepted:   # the ADG said go, the executor said no (SPEC §3.6 bug metric)
                log.add(float(env.t), "adg_mismatch", None, reason=result.reason)
            else:
                running.update(batch)
        info = env.tick()
        for name in info.arrived:
            done.add(running.pop(name))
            if all(n in done for n in adg.by_robot[name]):
                env.park(name)
    log.metrics.update(env.metrics())
    log.metrics["adg_mismatch"] = len(log.of_type("adg_mismatch"))
    return log


def run_online(grid: ArenaGrid, scenario: Scenario, policy: OnlinePolicy, method: str,
               use_delays: bool = True) -> EventLog:
    """Each tick: A_valid(s), the policy's choice, one env step (SPEC §5.3, §7.2)."""
    env = Env2D(grid, scenario, use_delays)
    log = env.log
    _meta(log, grid, scenario, method, use_delays)
    decision_ms, shielded = [], 0
    while not env.done:
        states = env.states
        valid = valid_joint_actions(grid, states)
        started = time.perf_counter()
        joint = policy.decide(grid, states, valid)
        decision_ms.append((time.perf_counter() - started) * 1000)
        preferred = getattr(policy, "preferred_unmasked", None)
        if preferred is not None and preferred(grid, states) not in valid:
            shielded += 1
        env.step(joint)
    log.metrics.update(env.metrics())
    log.metrics.update(
        shield_interventions=shielded,
        decision_ms_mean=round(statistics.fmean(decision_ms), 4) if decision_ms else None,
        decision_ms_p99=round(sorted(decision_ms)[int(0.99 * (len(decision_ms) - 1))], 4)
        if decision_ms else None)
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", type=Path, required=True, help="one scenario (PLAN §3.8)")
    parser.add_argument("--method", choices=("cbs_adg", "rule"), required=True)
    parser.add_argument("--no-delays", action="store_true")
    parser.add_argument("--grid", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    grid = ArenaGrid.load(args.grid)
    scenario = Scenario.from_dict(json.loads(args.scenario.read_text()))
    use_delays = not args.no_delays
    if args.method == "cbs_adg":
        log = run_cbs_adg(grid, scenario, use_delays)
    else:
        log = run_online(grid, scenario, RulePolicy(), "rule", use_delays)
    log.meta["git_commit"] = _git_commit()
    if args.out:
        log.write(args.out)
    print(json.dumps(log.metrics, indent=1))
    return 0 if log.metrics.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
