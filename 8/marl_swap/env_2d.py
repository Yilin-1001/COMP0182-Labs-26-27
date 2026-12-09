"""Fixed-tick 3-robot 2D environment on top of ExecutorCore (SPEC §4.2 item 6)."""

from __future__ import annotations

from marl_swap.eventlog import EventLog
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, RobotState, Scenario

MAX_TICKS = 120
NO_PROGRESS_TICKS = 20


class Env2D:
    def __init__(self, grid: ArenaGrid, scenario: Scenario, use_delays: bool = True):
        self.grid, self.scenario, self.use_delays = grid, scenario, use_delays

    def reset(self) -> dict[str, RobotState]:
        raise NotImplementedError

    def step(self, joint: dict[str, Action]) -> tuple[dict[str, RobotState], float, bool, bool]:
        """Returns (states, reward, terminal, truncated)."""
        raise NotImplementedError

    @property
    def log(self) -> EventLog:
        raise NotImplementedError
