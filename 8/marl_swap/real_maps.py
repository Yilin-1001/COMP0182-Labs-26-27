"""Localisation rasters and their matching planning grids for REAL previews."""
from functools import lru_cache
import math

from marl_swap.grid_builder import (
    ArenaGrid, DEFAULT_MAP, DEFAULT_OUT, LAB8, _read_map, blocked_squares, build_grid,
)

MAPS = {
    "custom": LAB8 / "maps/arena_real_1cm.yaml",
    "official": LAB8 / "maps/physical_arena.yaml",
}
OFFICIAL_LABEL = "maps/physical_arena.yaml"


@lru_cache(maxsize=2)
def planning_grid(name):
    path = MAPS[name]
    if name == "custom":
        # The custom planner uses the conservative 5 cm rendering of the same bricks.
        return ArenaGrid.load(DEFAULT_OUT, map_yaml=DEFAULT_MAP)
    # A 15 cm lattice in the official map frame. Phase and orientation chosen to
    # connect Lab 9 S1/S2 with the existing clearance and start tolerances.
    # This is a grid origin, not a transform between the two localisation maps.
    grid = build_grid(path, tx=-2.8572, ty=-0.3966, theta=math.radians(-11.5),
                      map_label=OFFICIAL_LABEL)
    if not grid.edges:
        raise ValueError(f"No connected planning grid for {path}")
    return grid


@lru_cache(maxsize=1)
def official_obstacles():
    spec = _read_map(MAPS["official"])
    return blocked_squares(spec["image"], spec["resolution"], spec["origin"])
