"""Nominal validity (SPEC §4.1) and the valid joint-action set (SPEC §4.4)."""

from __future__ import annotations

from dataclasses import dataclass

from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, Cell, RobotState


@dataclass(frozen=True)
class Violation:
    kind: str                  # "static", "vertex", "swap", "sync_clearance", "in_transit"
    robots: tuple[str, ...]
    detail: str = ""


def nominal_check(grid: ArenaGrid, cur: dict[str, Cell], nxt: dict[str, Cell]) -> Violation | None:
    raise NotImplementedError


def valid_joint_actions(grid: ArenaGrid, states: dict[str, RobotState]) -> list[dict[str, Action]]:
    """Idle robots enumerate 5 actions; in-transit and deferred robots keep their forced action.
    Deterministic order; the all-WAIT joint action is always included."""
    raise NotImplementedError


def tie_break_key(grid: ArenaGrid, states: dict[str, RobotState], joint: dict[str, Action]) -> tuple:
    """Larger is preferred: Δd tuple in rank order, then the Action declaration order (SPEC §5.3)."""
    raise NotImplementedError
