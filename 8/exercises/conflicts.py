"""Find a collision in a candidate schedule and give CBS two ways to avoid it."""

from __future__ import annotations

from itertools import combinations

from exercises.supplied.constraints import (
    Conflict, EdgeConstraint, VertexConstraint, validate_conflict,
)
from exercises.supplied.grid import Cell
from exercises.supplied.paths import (
    Path, check_separation, footprints_overlap, minimum_distance, position_at,
)

AgentRule = tuple[str, VertexConstraint | EdgeConstraint]


def vertex_conflict(a: Cell, b: Cell) -> bool:
    """Are the robots in the same cell at this step?"""
    return a == b


def edge_conflict(a0: Cell, a1: Cell, b0: Cell, b1: Cell) -> bool:
    """Do the robots swap two different cells in one step?"""
    # A really moves (not a wait) and the two robots trade places.
    return a0 != a1 and a0 == b1 and a1 == b0


def cross_conflict(a0: Cell, a1: Cell, b0: Cell, b1: Cell) -> bool:
    """Do two moves with four distinct endpoints meet between steps?

    Imagine two robots taking opposite diagonals across one square. Their
    cells differ at both ends, but both reach the centre halfway through.
    Use minimum_distance from exercises.supplied.paths to measure how close
    the two centres come, in cells.
    """
    if len({a0, a1, b0, b1}) != 4:
        return False  # shared endpoints are vertex or edge conflicts instead
    # The centres meet when their closest approach is (numerically) zero.
    return minimum_distance(a0, a1, b0, b1) < 1e-9


def clearance_conflict(
    a0: Cell, a1: Cell, b0: Cell, b1: Cell, *, step_m: float, min_separation_m: float,
) -> bool:
    """Optional exercise. Do the robots come closer than the required distance?

    One robot can turn out of a cell as another approaches it. Their centres
    may miss each other while their bodies overlap. Convert minimum_distance
    to metres using step_m. A parked robot's move starts and ends in one cell.
    Touching the specified boundary is allowed.
    """
    distance_m = minimum_distance(a0, a1, b0, b1) * step_m
    return footprints_overlap(distance_m, min_separation_m)


def detect_conflict(
    paths: dict[str, Path], *, step_m: float, min_separation_m: float = 0.0,
) -> Conflict | None:
    """Find one conflict in the schedule, or return None if the paths are clear.

    Start at step zero. Compare each pair in name order through the longest
    path. Use position_at from exercises.supplied.paths to include robots
    parked at their goals. Check all shared cells first, then the moves for a
    swap or crossing. Only check clearance when min_separation_m is positive.
    One conflict is enough for CBS to branch.
    """
    check_separation(step_m, min_separation_m)
    names = sorted(paths)
    pairs = list(combinations(names, 2))  # name order: (A, B), (A, C), (B, C)...
    horizon = max((len(path) for path in paths.values()), default=0)

    for step in range(horizon):
        # 1. shared cells at this step, for every pair
        for first, second in pairs:
            cell = position_at(paths[first], step)
            if vertex_conflict(cell, position_at(paths[second], step)):
                return Conflict("vertex", (first, second), step, (cell,))

        # 2. movements that arrive at this step (at step 0 everyone is parked)
        for first, second in pairs:
            previous = max(step - 1, 0)
            a0, a1 = position_at(paths[first], previous), position_at(paths[first], step)
            b0, b1 = position_at(paths[second], previous), position_at(paths[second], step)
            if step > 0 and edge_conflict(a0, a1, b0, b1):
                return Conflict("edge", (first, second), step, (a0, a1))
            if step > 0 and cross_conflict(a0, a1, b0, b1):
                return Conflict("cross", (first, second), step, (a0, a1, b0, b1))
            if min_separation_m > 0 and clearance_conflict(
                a0, a1, b0, b1, step_m=step_m, min_separation_m=min_separation_m,
            ):
                return Conflict("clearance", (first, second), step, (a0, a1, b0, b1))
    return None


def conflict_to_constraint(conflict: Conflict) -> tuple[AgentRule, AgentRule]:
    """Return two alternatives. Each child applies just one of them.

    If A and B both reach the centre cell at step 1, forbid A from that
    cell in one child and B in the other. For a swap, crossing or close
    pass during a move, forbid each robot's own directed move in its child.
    At step zero, forbid each robot's starting cell instead.
    """
    validate_conflict(conflict)
    first, second = conflict.agents
    step = conflict.step

    if conflict.kind == "vertex":
        (cell,) = conflict.cells
        return (
            (first, VertexConstraint(cell, step)),
            (second, VertexConstraint(cell, step)),
        )
    if conflict.kind == "edge":
        # only the first agent's move is stored; the second made the reverse
        source, target = conflict.cells
        return (
            (first, EdgeConstraint(source, target, step)),
            (second, EdgeConstraint(target, source, step)),
        )
    # cross or clearance: both robots' moves are stored as (a0, a1, b0, b1)
    a0, a1, b0, b1 = conflict.cells
    if step == 0:
        # overlapping footprints at the start: forbid each starting cell
        return (
            (first, VertexConstraint(a0, 0)),
            (second, VertexConstraint(b0, 0)),
        )
    return (
        (first, EdgeConstraint(a0, a1, step)),
        (second, EdgeConstraint(b0, b1, step)),
    )
