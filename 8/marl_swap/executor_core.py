"""The shared asynchronous executor (SPEC §4.2, PLAN §3.5). No time source and no ROS here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from marl_swap.eventlog import EventLog
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Move, RobotState

PairOrder = Literal["parallel", "first_then_second", "second_then_first"]


@dataclass(frozen=True)
class PairDistance:
    robots: tuple[str, str]
    distance_m: float


@dataclass
class BatchResult:
    accepted: bool
    start_now: list[str] = field(default_factory=list)
    deferred: dict[str, list[str]] = field(default_factory=dict)  # follower -> leaders
    reason: str = ""


def classify_pair(first: Move, second: Move, cell_m: float = 0.15, min_sep: float = 0.34) -> PairOrder:
    """Both moves already pass the synchronous check. Raises if no unique safe order exists."""
    raise NotImplementedError


class ExecutorCore:
    def __init__(self, grid: ArenaGrid, robots: dict[str, RobotState], log: EventLog):
        self.grid, self.robots, self.log = grid, robots, log

    def update_pose(self, name: str, xy: tuple[float, float], stamp: float) -> None:
        raise NotImplementedError

    def submit(self, batch: dict[str, Move]) -> BatchResult:
        raise NotImplementedError

    def mark_arrived(self, name: str) -> None:
        raise NotImplementedError

    def releasable(self) -> list[str]:
        raise NotImplementedError

    def start(self, name: str) -> Move:
        raise NotImplementedError

    def snapshot(self) -> dict[str, RobotState]:
        raise NotImplementedError

    def separation_status(self) -> list[PairDistance]:
        raise NotImplementedError
