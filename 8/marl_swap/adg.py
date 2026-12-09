"""Action dependency graph for executing a CBS plan (SPEC §4.3, PLAN §3.6)."""

from __future__ import annotations

from dataclasses import dataclass

from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Cell, Move


class AdgCycle(RuntimeError):
    """The plan cannot be dispatched: its dependencies form a cycle."""


@dataclass(frozen=True)
class AdgNode:
    robot: str
    index: int    # the robot's k-th move, waits removed
    step: int     # arrival step t in the CBS plan
    move: Move


class Adg:
    def __init__(self, nodes: list[AdgNode], edges: set[tuple[AdgNode, AdgNode]]):
        self.nodes, self.edges = nodes, edges

    @classmethod
    def from_paths(cls, grid: ArenaGrid, paths: dict[str, list[Cell]]) -> Adg:
        raise NotImplementedError

    def ready(self, done: set[AdgNode]) -> list[AdgNode]:
        raise NotImplementedError
