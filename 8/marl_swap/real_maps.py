"""Localisation rasters and their matching planning grids for REAL previews."""
from functools import lru_cache
import math

from marl_swap.grid_builder import (
    ArenaGrid, DEFAULT_MAP, DEFAULT_OUT, LAB8, SIM_ARENA, _read_map, blocked_squares, build_grid,
)

MAPS = {
    "custom": LAB8 / "maps/arena_real_1cm.yaml",
    "official": LAB8 / "maps/physical_arena.yaml",
}
OFFICIAL_LABEL = "maps/physical_arena.yaml"
CUSTOM_LABEL = "maps/arena_real_1cm.yaml"
MAP_FILES = {**MAPS, "sim": SIM_ARENA / "arena_real_1cm.yaml"}   # sim: Gazebo only, not a REAL choice
REAL_ARENA = LAB8.parent / "7" / "config" / "static" / "arena_real.json"
# At 0.17 m the outermost room rows no longer fit: 16 rows span 2.25 m and the 0.49 x 0.18 m
# arena leaves 2.24 m. 0.165 m keeps the exact SIM graph the DQN was trained on, with
# 1.3 cm beyond the robot's 0.152 m circumscribed radius.
CUSTOM_R_WALL_M = 0.165


@lru_cache(maxsize=3)
def planning_grid(name):
    if name == "sim":
        # The SIM planner uses the conservative 5 cm rendering of the same bricks.
        return ArenaGrid.load(DEFAULT_OUT, map_yaml=DEFAULT_MAP)
    path = MAPS[name]
    if name == "custom":
        # Phase chosen so that cells and edges equal the SIM grid's (test_real_maps).
        return build_grid(path, tx=-0.32, ty=-0.33, r_wall=CUSTOM_R_WALL_M,
                          arena_json=REAL_ARENA, map_label=CUSTOM_LABEL)
    # A 15 cm lattice in the official map frame. Phase and orientation chosen to
    # connect Lab 9 S1/S2 with the existing clearance and start tolerances.
    # This is a grid origin, not a transform between the two localisation maps.
    grid = build_grid(path, tx=-2.8572, ty=-0.3966, theta=math.radians(-11.5),
                      map_label=OFFICIAL_LABEL)
    if not grid.edges:
        raise ValueError(f"No connected planning grid for {path}")
    return grid


def map_name_of(grid):
    return {OFFICIAL_LABEL: "official", CUSTOM_LABEL: "custom"}.get(grid.meta.map_yaml, "sim")


@lru_cache(maxsize=1)
def official_obstacles():
    spec = _read_map(MAPS["official"])
    return blocked_squares(spec["image"], spec["resolution"], spec["origin"])
