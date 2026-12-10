"""Nominal validity (SPEC §4.1) and the valid joint-action set (SPEC §4.4)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from marl_swap.geometry import EPS, segment_segment_distance, sync_min_distance
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, Cell, RobotState, Status

ACTION_ORDER = {action: index for index, action in enumerate(Action)}


@dataclass(frozen=True)
class Violation:
    kind: str                  # "static", "vertex", "swap", "sync_clearance", "in_transit"
    robots: tuple[str, ...]
    detail: str = ""


def nominal_check(grid: ArenaGrid, cur: dict[str, Cell], nxt: dict[str, Cell]) -> Violation | None:
    """SPEC §4.1 for robots that all start at cell centres; None when the step is valid."""
    names = sorted(cur)
    for name in names:
        u, v = cur[name], nxt[name]
        if v not in grid.cells or (u != v and not grid.has_edge(u, v)):
            return Violation("static", (name,), f"{u} -> {v}")
    for a, b in itertools.combinations(names, 2):
        if nxt[a] == nxt[b]:
            return Violation("vertex", (a, b), f"both at {nxt[a]}")
        if cur[a] != nxt[a] and cur[a] == nxt[b] and nxt[a] == cur[b]:
            return Violation("swap", (a, b), f"{cur[a]} <-> {cur[b]}")
        distance = sync_min_distance(grid.center(cur[a]), grid.center(nxt[a]),
                                     grid.center(cur[b]), grid.center(nxt[b]))
        if distance < grid.meta.min_sep - EPS:
            return Violation("sync_clearance", (a, b), f"{distance:.4f} m")
    return None


def pad_paths(paths: dict[str, list[Cell]]) -> dict[str, list[Cell]]:
    """Equal lengths: a robot that has arrived stays (parked) at its last cell."""
    horizon = max(len(p) for p in paths.values())
    return {n: [tuple(c) for c in p] + [tuple(p[-1])] * (horizon - len(p)) for n, p in paths.items()}


def plan_violation(grid: ArenaGrid, paths: dict[str, list[Cell]]) -> tuple[int, Violation] | None:
    """First (step, violation) of a whole plan under nominal_check, parked robots included."""
    padded = pad_paths(paths)
    horizon = len(next(iter(padded.values())))
    for t in range(horizon - 1):
        violation = nominal_check(grid, {n: p[t] for n, p in padded.items()},
                                  {n: p[t + 1] for n, p in padded.items()})
        if violation is not None:
            return t, violation
    return None


def remaining_sweep(grid: ArenaGrid, state: RobotState) -> tuple[tuple[float, float], tuple[float, float]]:
    """What a robot will still sweep: from its pose to its edge's end, or its whole edge
    if it has not started (DEFERRED), or just its position when it is not moving."""
    if state.status is Status.IN_TRANSIT and state.committed is not None:
        return state.pose_xy, grid.center(state.committed.target)
    if state.status is Status.DEFERRED and state.committed is not None:
        return grid.center(state.committed.source), grid.center(state.committed.target)
    return state.pose_xy, state.pose_xy


def is_moving(state: RobotState) -> bool:
    return state.status in (Status.IN_TRANSIT, Status.DEFERRED)


def forced_action(state: RobotState) -> Action:
    if is_moving(state) and state.committed is not None:
        return state.committed.action
    return Action.WAIT


def valid_joint_actions(grid: ArenaGrid, states: dict[str, RobotState],
                        sweep_sep: float | None = None) -> list[dict[str, Action]]:
    """Joint actions for every robot. Idle robots enumerate their legal actions; moving
    (in transit or deferred) and parked robots keep their forced action. A combination is
    kept when the robots that start now pass nominal_check among themselves and against the
    robots standing still, and every new move keeps sweep_sep (default min_sep; the ROS
    executor's measured_sep, which adds its localisation margin) from each moving robot's
    remaining sweep, as ExecutorCore.submit checks it. Deterministic order; the all-WAIT
    combination is always included."""
    names = sorted(states)
    options = []
    for name in names:
        state = states[name]
        if state.status is Status.IDLE:
            options.append([a for a in Action if grid.legal(state.cell, a)])
        else:
            options.append([forced_action(state)])
    moving = [n for n in names if is_moving(states[n])]
    sweeps = {n: remaining_sweep(grid, states[n]) for n in moving}
    result = []
    for combo in itertools.product(*options):
        joint = dict(zip(names, combo))
        if joint_violation(grid, states, joint, sweeps, sweep_sep) is None:
            result.append(joint)
    return result


def joint_violation(grid: ArenaGrid, states: dict[str, RobotState], joint: dict[str, Action],
                    sweeps: dict | None = None, sweep_sep: float | None = None) -> Violation | None:
    names = sorted(states)
    still = [n for n in names if not is_moving(states[n])]
    cur = {n: states[n].cell for n in still}
    nxt = {n: joint[n].apply(states[n].cell) for n in still}
    violation = nominal_check(grid, cur, nxt)
    if violation is not None:
        return violation
    if sweeps is None:
        sweeps = {n: remaining_sweep(grid, states[n]) for n in names if is_moving(states[n])}
    sep = grid.meta.min_sep if sweep_sep is None else sweep_sep
    for n in still:
        if joint[n] is Action.WAIT:      # only robots that start a move, as ExecutorCore._check
            continue
        a, b = grid.center(cur[n]), grid.center(nxt[n])
        for m, (p, q) in sweeps.items():
            if nxt[n] == states[m].committed.target:
                return Violation("vertex", (n, m), f"{n} enters {nxt[n]}, the target of moving {m}")
            distance = segment_segment_distance(a, b, p, q)
            if distance < sep - EPS:
                return Violation("in_transit", (n, m), f"{distance:.4f} m to {m}'s remaining sweep")
    return None


def target_of(state: RobotState, action: Action) -> Cell:
    if is_moving(state) and state.committed is not None:
        return state.committed.target
    return action.apply(state.cell)


def priority_order(grid: ArenaGrid, states: dict[str, RobotState]) -> list[str]:
    """Most remaining shortest-path steps first; ties A > B > C (SPEC §5.2 rank)."""
    return sorted(states, key=lambda n: (-grid.dist(states[n].cell, states[n].goal), n))


def ranks(grid: ArenaGrid, states: dict[str, RobotState]) -> dict[str, float]:
    order = priority_order(grid, states)
    if len(order) == 1:
        return {order[0]: 1.0}
    return {name: 1.0 - k / (len(order) - 1) for k, name in enumerate(order)}


def tie_break_key(grid: ArenaGrid, states: dict[str, RobotState], joint: dict[str, Action]) -> tuple:
    """Larger is preferred: Δd in rank order, then the Action declaration order (SPEC §5.3)."""
    order = priority_order(grid, states)
    progress = tuple(grid.dist(states[n].cell, states[n].goal)
                     - grid.dist(target_of(states[n], joint[n]), states[n].goal) for n in order)
    return progress + tuple(-ACTION_ORDER[joint[n]] for n in order)
