"""Lab 8 CBS (with edge blocking in the low level) and the shortest-path rule baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, Cell, RobotState


class OnlinePolicy(Protocol):
    def decide(self, grid: ArenaGrid, states: dict[str, RobotState],
               valid: list[dict[str, Action]]) -> dict[str, Action]: ...


@dataclass(frozen=True)
class Exhausted:
    """exercises.supplied.planner_api.SearchLimitReached was raised."""
    expansions: int


class CbsPlanner:
    def __init__(self, max_expansions: int = 10000, min_separation_m: float = 0.34):
        self.max_expansions, self.min_separation_m = max_expansions, min_separation_m

    def plan(self, grid: ArenaGrid, starts: dict[str, Cell],
             goals: dict[str, Cell]) -> dict[str, list[Cell]] | Exhausted | None:
        raise NotImplementedError


class RulePolicy:
    """Maximise the summed shortest-path decrease; ties by validity.tie_break_key."""

    def decide(self, grid, states, valid):
        raise NotImplementedError
