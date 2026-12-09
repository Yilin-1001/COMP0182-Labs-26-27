"""Frozen test and validation sets, scenario H, witnesses, evaluation and statistics."""

from __future__ import annotations

from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Scenario


def generate_subset(grid: ArenaGrid, subset: str, count: int, seed: int) -> list[Scenario]:
    raise NotImplementedError


def search_scenario_h(grid: ArenaGrid, seed: int) -> Scenario:
    raise NotImplementedError
