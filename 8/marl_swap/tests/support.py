"""Shared test helpers: an open grid and an asynchronous executor run."""

from __future__ import annotations

import itertools
import math
import random

from marl_swap.eventlog import EventLog
from marl_swap.executor_core import ExecutorCore
from marl_swap.grid_builder import ArenaGrid, GridMeta, _all_pairs
from marl_swap.model import Cell, RobotState, Status


def open_grid(columns: int, rows: int) -> ArenaGrid:
    """Every cell and every 4-neighbour edge of a columns x rows rectangle, no walls."""
    cells = frozenset((i, j) for i in range(columns) for j in range(rows))
    edges = frozenset(e for c in cells for e in ((c, (c[0] + 1, c[1])), (c, (c[0], c[1] + 1)))
                      if e[1] in cells)
    meta = GridMeta("open", "", 0.0, 0.0, 0.0, (columns, rows))
    return ArenaGrid(meta, cells, edges, {e: 1.0 for e in edges}, {}, {}, _all_pairs(cells, edges))


def states_at(grid: ArenaGrid, cells: dict[str, Cell], goals: dict[str, Cell] | None = None):
    goals = goals or cells
    return {n: RobotState(n, c, goals[n], pose_xy=grid.center(c)) for n, c in cells.items()}


def position(grid: ArenaGrid, state: RobotState) -> tuple[float, float]:
    """Where the robot physically is: deferred robots have not left their source."""
    if state.status is Status.IN_TRANSIT:
        return state.pose_xy
    return grid.center(state.cell)


def closest_pair(grid: ArenaGrid, robots: dict[str, RobotState]) -> float:
    return min(math.dist(position(grid, robots[a]), position(grid, robots[b]))
               for a, b in itertools.combinations(sorted(robots), 2))


class AsyncRun:
    """Moves in-transit robots by random fractions of their edge, a few sub-steps at a
    time, so that the closest approach is sampled finely; some ticks stall a robot."""

    def __init__(self, grid: ArenaGrid, robots: dict[str, RobotState], seed: int, substeps: int = 10):
        self.grid, self.rng, self.substeps = grid, random.Random(seed), substeps
        self.log = EventLog()
        self.core = ExecutorCore(grid, robots, self.log)
        self.closest = math.inf

    def tick(self) -> list[str]:
        """Advance one tick; return the robots that arrived."""
        robots = self.core.robots
        speed = {n: self.rng.choice([0.0, 0.1, 0.25, 0.5, 1.0]) for n in robots}
        arrived = []
        for _ in range(self.substeps):
            for name in list(self.core.releasable()):
                self.core.start(name)
            for name, state in sorted(robots.items()):
                if state.status is not Status.IN_TRANSIT:
                    continue
                a, b = self.grid.center(state.committed.source), self.grid.center(state.committed.target)
                t = min(1.0, state.progress + speed[name] / self.substeps)
                self.core.update_pose(name, (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])), 0.0)
                if t >= 1.0:
                    self.core.mark_arrived(name)
                    arrived.append(name)
            self.closest = min(self.closest, closest_pair(self.grid, robots))
        return arrived
