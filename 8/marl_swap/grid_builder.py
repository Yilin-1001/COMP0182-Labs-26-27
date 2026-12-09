"""Build the 15 cm arena_grid from the occupancy map (SPEC §2, PLAN §3.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from marl_swap.model import Action, Cell

CELL_M = 0.15
R_WALL_M = 0.17
MIN_SEP_M = 0.34


@dataclass(frozen=True)
class GridMeta:
    map_yaml: str
    map_sha256: str
    tx: float
    ty: float
    theta: float
    shape: tuple[int, int]         # (columns, rows)
    cell_m: float = CELL_M
    r_wall: float = R_WALL_M
    min_sep: float = MIN_SEP_M


@dataclass(frozen=True)
class ArenaGrid:
    meta: GridMeta
    cells: frozenset[Cell]                     # V_main
    edges: frozenset[frozenset[Cell]]          # undirected edges that passed the clearance check
    rooms: dict[str, frozenset[Cell]]          # "B1".."F3"
    doorways: dict[str, frozenset[Cell]]       # logging, plotting and delay triggers only
    distances: dict[Cell, dict[Cell, int]]     # all-pairs shortest path steps inside V_main

    def neighbours(self, c: Cell) -> list[Cell]:
        """E, W, N, S order, as exercises.supplied.grid.Grid.neighbours."""
        raise NotImplementedError

    def legal(self, c: Cell, a: Action) -> bool:
        raise NotImplementedError

    def dist(self, u: Cell, g: Cell) -> int:
        raise NotImplementedError

    def center(self, c: Cell) -> tuple[float, float]:
        """Cell centre in arena_grid metres."""
        raise NotImplementedError

    def to_map(self, xy: tuple[float, float]) -> tuple[float, float]:
        raise NotImplementedError

    def from_map(self, xy: tuple[float, float]) -> tuple[float, float]:
        raise NotImplementedError

    def to_lab8_costmap(self):
        """0.15 m costmap: cost 0 inside V_main, 254 elsewhere, for exercises.cbs.CBS."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path, map_yaml: Path | None = None) -> ArenaGrid:
        """Refuse a file whose map SHA-256 differs from the current map."""
        raise NotImplementedError


def build_grid(map_yaml: Path, tx: float | None = None, ty: float | None = None,
               theta: float = 0.0, r_wall: float = R_WALL_M) -> ArenaGrid:
    """tx, ty default to the YAML origin (the θ = 0 simulation map)."""
    raise NotImplementedError
