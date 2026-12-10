"""Lab 8 CBS (with edge blocking in the low level) and the shortest-path rule baseline.

SPEC §7.1 methods 1 and 2, PLAN §3.7.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Protocol

from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, Cell, RobotState, Status
from marl_swap.validity import target_of, tie_break_key


class OnlinePolicy(Protocol):
    def decide(self, grid: ArenaGrid, states: dict[str, RobotState],
               valid: list[dict[str, Action]]) -> dict[str, Action]: ...


@dataclass(frozen=True)
class Exhausted:
    """exercises.supplied.planner_api.SearchLimitReached was raised."""
    expansions: int


# ------------------------------------------------------------------------- CBS
def blocked_edges(grid: ArenaGrid) -> frozenset[tuple[Cell, Cell]]:
    """Ordered pairs of neighbouring V_main cells whose edge failed the clearance check."""
    out = set()
    for u in grid.cells:
        for v in ((u[0] + 1, u[1]), (u[0] - 1, u[1]), (u[0], u[1] + 1), (u[0], u[1] - 1)):
            if v in grid.cells and not grid.has_edge(u, v):
                out.add((u, v))
    return frozenset(out)


class _EdgeBlockedGrid:
    """A Lab 8 Grid whose neighbours() leaves out blocked edges; everything else delegates."""

    def __init__(self, grid, blocked):
        self._grid, self._blocked = grid, blocked

    def neighbours(self, cell):
        return [n for n in self._grid.neighbours(cell) if (cell, n) not in self._blocked]

    def __getattr__(self, name):
        return getattr(self._grid, name)


def edge_blocking_low_level(grid: ArenaGrid):
    """Lab 8 space_time_a_star, unchanged when no edge is blocked (the current map);
    otherwise run with a grid whose neighbours skip the blocked edges."""
    from exercises import space_time_astar
    from exercises.space_time_astar import space_time_a_star

    blocked = blocked_edges(grid)
    if not blocked:
        return space_time_a_star

    def low_level(**arguments):
        original = space_time_astar.checked_grid
        space_time_astar.checked_grid = lambda costmap: _EdgeBlockedGrid(original(costmap), blocked)
        try:
            return space_time_a_star(**arguments)
        finally:
            space_time_astar.checked_grid = original

    return low_level


class CbsPlanner:
    """Lab 8 CBS, high level unchanged, on grid.to_lab8_costmap() (SPEC §7.1 method 1)."""

    def __init__(self, max_expansions: int = 10000, min_separation_m: float = 0.34):
        self.max_expansions, self.min_separation_m = max_expansions, min_separation_m
        self.last_planning_ms: float | None = None

    def plan(self, grid: ArenaGrid, starts: dict[str, Cell],
             goals: dict[str, Cell]) -> dict[str, list[Cell]] | Exhausted | None:
        from exercises.cbs import CBS
        from exercises.supplied.planner_api import SearchLimitReached

        started = time.perf_counter()
        try:
            paths = CBS(grid.to_lab8_costmap(), {n: tuple(c) for n, c in starts.items()},
                        {n: tuple(c) for n, c in goals.items()}, edge_blocking_low_level(grid),
                        self.max_expansions, self.min_separation_m).plan()
        except SearchLimitReached:
            return Exhausted(self.max_expansions)
        finally:
            self.last_planning_ms = (time.perf_counter() - started) * 1000
        return None if paths is None else {n: [tuple(c) for c in p] for n, p in paths.items()}


# ------------------------------------------------------------------ rule policy
def progress_sum(grid: ArenaGrid, states: dict[str, RobotState], joint: dict[str, Action]) -> int:
    """Σ Δd_i: shortest-path steps gained; moving robots count their committed edge."""
    return sum(grid.dist(s.cell, s.goal) - grid.dist(target_of(s, joint[n]), s.goal)
               for n, s in states.items())


def static_joint_actions(grid: ArenaGrid, states: dict[str, RobotState]) -> list[dict[str, Action]]:
    """Every joint action that only respects walls: what a policy would pick unmasked."""
    names = sorted(states)
    options = [[a for a in Action if grid.legal(states[n].cell, a)]
               if states[n].status is Status.IDLE else [_forced(states[n])] for n in names]
    return [dict(zip(names, combo)) for combo in itertools.product(*options)]


def _forced(state: RobotState) -> Action:
    if state.status in (Status.IN_TRANSIT, Status.DEFERRED) and state.committed is not None:
        return state.committed.action
    return Action.WAIT


class RulePolicy:
    """Maximise the summed shortest-path decrease; ties by validity.tie_break_key (SPEC §5.3)."""

    def score(self, grid, states, joint):
        return (progress_sum(grid, states, joint), tie_break_key(grid, states, joint))

    def decide(self, grid, states, valid):
        return max(valid, key=lambda joint: self.score(grid, states, joint))

    def preferred_unmasked(self, grid, states):
        """The joint action it would pick if only walls were checked (shield metric, SPEC §7.2)."""
        return self.decide(grid, states, static_joint_actions(grid, states))
