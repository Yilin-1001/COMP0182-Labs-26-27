"""Step 1: the 15 cm arena_grid reproduces SPEC §2.3 (PLAN step 1)."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from exercises.supplied.grid import Grid
from marl_swap.grid_builder import (
    DEFAULT_ARENA, DEFAULT_MAP, DEFAULT_OUT, ArenaGrid, build_grid, read_pgm,
)
from marl_swap.model import Action


@lru_cache(maxsize=None)
def real_grid(r_wall=0.17):
    return build_grid(DEFAULT_MAP, r_wall=r_wall, arena_json=DEFAULT_ARENA)


def test_spec_metrics():
    grid = real_grid()
    report = grid.report()
    assert report["cells"] == 138
    assert report["edges"] == 205
    assert report["min_edge_clearance_m"] == pytest.approx(0.175, abs=1e-9)
    assert report["diameter_steps"] == 31
    assert (grid.meta.tx, grid.meta.ty, grid.meta.theta) == (-0.31, -0.30, 0.0)


def test_every_adjacent_pair_is_an_edge_on_this_map():
    grid = real_grid()
    pairs = {(c, (c[0] + 1, c[1])) for c in grid.cells if (c[0] + 1, c[1]) in grid.cells}
    pairs |= {(c, (c[0], c[1] + 1)) for c in grid.cells if (c[0], c[1] + 1) in grid.cells}
    assert pairs == set(grid.edges)


def test_single_component_and_symmetric_distances():
    grid = real_grid()
    cells = sorted(grid.cells)
    for u in cells[::7]:
        assert set(grid.distances[u]) == grid.cells
        for v in cells[::11]:
            assert grid.dist(u, v) == grid.dist(v, u)


def test_r_wall_sensitivity():
    assert len(real_grid(0.18).cells) == 60


def test_rooms_partition():
    grid = real_grid()
    assert {name: len(c) for name, c in grid.rooms.items()} == {
        "B1": 15, "B2": 3, "B3": 12, "F1": 11, "F2": 3, "F3": 12}
    labelled = [c for cells in [*grid.rooms.values(), *grid.doorways.values()] for c in cells]
    assert len(labelled) == len(set(labelled))      # rooms and doorways never overlap
    assert all(grid.doorways[name] for name in grid.rooms)
    for name, room in grid.rooms.items():           # every room reaches the corridor centre
        assert all(grid.dist(c, (12, 11)) < 31 for c in room), name


def test_neighbours_and_legal_match_lab8_grid():
    grid = real_grid()
    lab8 = Grid.from_costmap(grid.to_lab8_costmap())
    assert lab8.free_count == 138 and not lab8.allow_diagonals
    for c in grid.cells:
        assert grid.neighbours(c) == lab8.neighbours(c)
        assert lab8.cell_to_map(c) == pytest.approx(grid.to_map(grid.center(c)))
        for action in Action:
            assert grid.legal(c, action) == (action is Action.WAIT or action.apply(c) in grid.neighbours(c))


def test_saved_file_matches_a_fresh_build(tmp_path):
    saved = ArenaGrid.load(DEFAULT_OUT, map_yaml=DEFAULT_MAP)
    fresh = real_grid()
    assert saved.cells == fresh.cells and saved.edges == fresh.edges
    assert saved.rooms == fresh.rooms and saved.doorways == fresh.doorways
    assert saved.distances == fresh.distances
    assert saved.meta.map_sha256 == fresh.meta.map_sha256


def test_load_refuses_another_map(tmp_path):
    image = read_pgm(DEFAULT_MAP.parent / "arena_real.pgm").copy()
    image[0, 0] = 0 if image[0, 0] else 254
    other = _write_map(tmp_path, image, (-0.31, -0.30))
    with pytest.raises(ValueError, match="another map"):
        ArenaGrid.load(DEFAULT_OUT, map_yaml=other)


def test_to_map_round_trip_at_any_angle():
    grid = real_grid()
    rotated = ArenaGrid(grid.meta.__class__(**{**grid.meta.__dict__, "theta": math.radians(30)}),
                        grid.cells, grid.edges, grid.edge_clearance_m, {}, {}, grid.distances)
    for xy in [(0.0, 0.0), (1.2, -0.4), (2.5, 3.1)]:
        assert rotated.from_map(rotated.to_map(xy)) == pytest.approx(xy, abs=1e-12)


@pytest.mark.parametrize("quarter_turns", [1, 2, 3])
def test_rotated_map_gives_the_same_grid(tmp_path, quarter_turns):
    """Rotate the image by 90° steps (exact for pixels) and give the matching (tx, ty, θ)."""
    image = read_pgm(DEFAULT_MAP.parent / "arena_real.pgm")
    res, (ox, oy) = 0.05, (-0.31, -0.30)
    height, width = image.shape
    corners = np.array([[ox, oy], [ox + width * res, oy], [ox, oy + height * res],
                        [ox + width * res, oy + height * res]])
    angle = quarter_turns * math.pi / 2
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    turned = corners @ rot.T
    new_origin = tuple(np.round(turned.min(axis=0), 9))
    path = _write_map(tmp_path, np.rot90(image, quarter_turns), new_origin)
    tx, ty = rot @ np.array([ox, oy])
    grid = build_grid(path, tx=float(tx), ty=float(ty), theta=angle)
    base = real_grid()
    assert grid.cells == base.cells and grid.edges == base.edges
    for edge, value in base.edge_clearance_m.items():
        assert grid.edge_clearance_m[edge] == pytest.approx(value, abs=1e-9)


def _write_map(folder: Path, image: np.ndarray, origin) -> Path:
    height, width = image.shape
    (folder / "map.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode() + image.astype(np.uint8).tobytes())
    yaml_path = folder / "map.yaml"
    yaml_path.write_text(f"image: map.pgm\nresolution: 0.05\norigin: [{origin[0]}, {origin[1]}, 0]\n"
                         "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return yaml_path
