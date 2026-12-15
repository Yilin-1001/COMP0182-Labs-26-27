"""Build the 15 cm arena_grid from the occupancy map (SPEC §2, PLAN §3.2).

    python3 -m marl_swap.grid_builder            # rebuild marl_swap/data/grid_arena_real.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from exercises.supplied.grid import Grid, planar_origin
from marl_swap.geometry import EPS, segment_to_pixel_squares_distance
from marl_swap.model import Action, Cell

CELL_M = 0.15
R_WALL_M = 0.17
MIN_SEP_M = 0.34
FREE_PIXEL = 254

LAB8 = Path(__file__).resolve().parents[1]
# SIM and the benchmarks keep the 0.50 x 0.17 m bricks they were run on; the hardware
# arena (0.49 x 0.18 m, Lab 7's arena_real.json) has its own grid in real_maps.py.
SIM_ARENA = LAB8 / "maps" / "sim_arena"
DEFAULT_MAP = SIM_ARENA / "arena_real.yaml"
DEFAULT_ARENA = SIM_ARENA / "arena_real.json"
DEFAULT_OUT = LAB8 / "marl_swap" / "data" / "grid_arena_real.json"
DOOR_DEPTH_M = 0.2   # doorway cells lie within this distance of the divider ends


@dataclass(frozen=True)
class GridMeta:
    map_yaml: str
    map_sha256: str
    tx: float
    ty: float
    theta: float
    shape: tuple[int, int]         # (columns, rows); cell indices are never negative
    cell_m: float = CELL_M
    r_wall: float = R_WALL_M
    min_sep: float = MIN_SEP_M


def _edge(u: Cell, v: Cell) -> tuple[Cell, Cell]:
    return (u, v) if u <= v else (v, u)


@dataclass(frozen=True, eq=False)
class ArenaGrid:
    meta: GridMeta
    cells: frozenset[Cell]                     # V_main
    edges: frozenset[tuple[Cell, Cell]]        # sorted cell pairs that passed the clearance check
    edge_clearance_m: dict[tuple[Cell, Cell], float]
    rooms: dict[str, frozenset[Cell]]          # "B1".."F3"
    doorways: dict[str, frozenset[Cell]]       # logging, plotting and delay triggers only
    distances: dict[Cell, dict[Cell, int]]     # all-pairs shortest path steps inside V_main

    # ------------------------------------------------------------------ graph
    def has_edge(self, u: Cell, v: Cell) -> bool:
        return _edge(u, v) in self.edges

    def neighbours(self, c: Cell) -> list[Cell]:
        """E, W, N, S order, as exercises.supplied.grid.Grid.neighbours."""
        if c not in self.cells:
            return []
        x, y = c
        return [n for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if self.has_edge(c, n)]

    def legal(self, c: Cell, a: Action) -> bool:
        if c not in self.cells:
            return False
        return a is Action.WAIT or self.has_edge(c, a.apply(c))

    def dist(self, u: Cell, g: Cell) -> int:
        try:
            return self.distances[u][g]
        except KeyError:
            raise ValueError(f"No path from {u} to {g} inside V_main") from None

    # ------------------------------------------------------------ coordinates
    def center(self, c: Cell) -> tuple[float, float]:
        """Cell centre in arena_grid metres."""
        return ((c[0] + 0.5) * self.meta.cell_m, (c[1] + 0.5) * self.meta.cell_m)

    def to_map(self, xy: tuple[float, float]) -> tuple[float, float]:
        cos, sin = math.cos(self.meta.theta), math.sin(self.meta.theta)
        return (self.meta.tx + cos * xy[0] - sin * xy[1], self.meta.ty + sin * xy[0] + cos * xy[1])

    def from_map(self, xy: tuple[float, float]) -> tuple[float, float]:
        cos, sin = math.cos(self.meta.theta), math.sin(self.meta.theta)
        dx, dy = xy[0] - self.meta.tx, xy[1] - self.meta.ty
        return (cos * dx + sin * dy, -sin * dx + cos * dy)

    def cell_of(self, xy: tuple[float, float]) -> Cell:
        """The cell containing an arena_grid point."""
        return (math.floor(xy[0] / self.meta.cell_m), math.floor(xy[1] / self.meta.cell_m))

    # ------------------------------------------------------------------ Lab 8
    def to_lab8_costmap(self):
        """0.15 m costmap: cost 0 inside V_main, 254 elsewhere, for exercises.cbs.CBS.

        Its origin is the arena_grid origin in the map frame when θ = 0. CBS only
        uses cells and the resolution; blocked edges are handled by the low level.
        """
        width, height = self.meta.shape
        costs = tuple(0 if (x, y) in self.cells else 254
                      for y in range(height) for x in range(width))
        origin = (self.meta.tx, self.meta.ty) if self.meta.theta == 0 else (0.0, 0.0)
        grid = Grid(width, height, costs, resolution=self.meta.cell_m,
                    origin=planar_origin(*origin), frame_id="arena_grid", allow_diagonals=False)
        return grid.as_costmap()

    # ------------------------------------------------------------- report/IO
    def report(self) -> dict:
        diameter = max(max(row.values()) for row in self.distances.values())
        return {
            "cells": len(self.cells),
            "edges": len(self.edges),
            "min_edge_clearance_m": round(min(self.edge_clearance_m.values()), 6),
            "diameter_steps": diameter,
            "rooms": {name: len(cells) for name, cells in sorted(self.rooms.items())},
        }

    def to_dict(self) -> dict:
        order = sorted(self.cells)
        return {
            "meta": {**self.meta.__dict__, "shape": list(self.meta.shape)},
            "cells": [list(c) for c in order],
            "edges": [[list(u), list(v), round(self.edge_clearance_m[(u, v)], 9)]
                      for u, v in sorted(self.edges)],
            "rooms": {k: sorted(list(c) for c in v) for k, v in sorted(self.rooms.items())},
            "doorways": {k: sorted(list(c) for c in v) for k, v in sorted(self.doorways.items())},
            "distances": [[self.distances[u][v] for v in order] for u in order],
            "index_note": "distances[i][j] uses the order of 'cells'",
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")) + "\n")

    @classmethod
    def load(cls, path: Path, map_yaml: Path | None = None) -> ArenaGrid:
        """Refuse a file whose map SHA-256 differs from map_yaml's image (when given)."""
        data = json.loads(Path(path).read_text())
        meta = GridMeta(**{**data["meta"], "shape": tuple(data["meta"]["shape"])})
        if map_yaml is not None:
            current = _read_map(Path(map_yaml))["sha256"]
            if current != meta.map_sha256:
                raise ValueError(f"{path} was built from another map (SHA-256 differs); rebuild it")
        order = [tuple(c) for c in data["cells"]]
        edges, clearance = set(), {}
        for u, v, value in data["edges"]:
            key = _edge(tuple(u), tuple(v))
            edges.add(key)
            clearance[key] = value
        distances = {u: {v: data["distances"][i][j] for j, v in enumerate(order)}
                     for i, u in enumerate(order)}
        return cls(meta, frozenset(order), frozenset(edges), clearance,
                   {k: frozenset(tuple(c) for c in v) for k, v in data["rooms"].items()},
                   {k: frozenset(tuple(c) for c in v) for k, v in data["doorways"].items()},
                   distances)


# ---------------------------------------------------------------------- build
def read_pgm(path: Path) -> np.ndarray:
    """Read a binary (P5) PGM with comments; row 0 is the top of the image."""
    raw = path.read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:
        while raw[i:i + 1].isspace():
            i += 1
        if raw[i:i + 1] == b"#":
            while raw[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not raw[j:j + 1].isspace():
            j += 1
        tokens.append(raw[i:j])
        i = j
    if tokens[0] != b"P5" or int(tokens[3]) > 255:
        raise ValueError(f"{path}: expected an 8-bit binary PGM")
    width, height = int(tokens[1]), int(tokens[2])
    pixels = np.frombuffer(raw[i + 1:i + 1 + width * height], dtype=np.uint8)
    if pixels.size != width * height:
        raise ValueError(f"{path}: truncated image")
    return pixels.reshape(height, width)


def _read_map(map_yaml: Path) -> dict:
    spec = yaml.safe_load(map_yaml.read_text())
    image = (map_yaml.parent / spec["image"]).resolve()
    return {
        "image": read_pgm(image),
        "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "resolution": float(spec["resolution"]),
        "origin": (float(spec["origin"][0]), float(spec["origin"][1])),
        "origin_yaw": float(spec["origin"][2]) if len(spec["origin"]) > 2 else 0.0,
    }


def blocked_squares(image: np.ndarray, resolution: float, origin: tuple[float, float]) -> np.ndarray:
    """Every non-free pixel as a closed square (x0, y0, x1, y1) in the map frame."""
    height = image.shape[0]
    rows, cols = np.nonzero(image != FREE_PIXEL)
    x0 = origin[0] + cols * resolution
    y0 = origin[1] + (height - 1 - rows) * resolution
    return np.stack([x0, y0, x0 + resolution, y0 + resolution], axis=1)


def _components(cells: set[Cell], edges: set[tuple[Cell, Cell]]) -> list[set[Cell]]:
    adjacent: dict[Cell, list[Cell]] = {c: [] for c in cells}
    for u, v in edges:
        adjacent[u].append(v)
        adjacent[v].append(u)
    seen: set[Cell] = set()
    parts = []
    for start in sorted(cells):
        if start in seen:
            continue
        part, queue = {start}, deque([start])
        seen.add(start)
        while queue:
            for nxt in adjacent[queue.popleft()]:
                if nxt not in seen:
                    seen.add(nxt)
                    part.add(nxt)
                    queue.append(nxt)
        parts.append(part)
    # largest first; ties go to the part holding the smallest cell (deterministic)
    return sorted(parts, key=lambda p: (-len(p), min(p)))


def _all_pairs(cells: frozenset[Cell], edges: frozenset[tuple[Cell, Cell]]) -> dict:
    adjacent: dict[Cell, list[Cell]] = {c: [] for c in cells}
    for u, v in edges:
        adjacent[u].append(v)
        adjacent[v].append(u)
    table = {}
    for source in cells:
        dist, queue = {source: 0}, deque([source])
        while queue:
            u = queue.popleft()
            for v in adjacent[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        table[source] = dist
    return table


def _rooms(grid_cells: frozenset[Cell], center_in_arena, arena_json: Path):
    """Rooms and doorways from the divider bricks of arena_real.json (SPEC §2.2)."""
    walls = {w["name"]: w["bounds_m"] for w in json.loads(arena_json.read_text())["walls"]}

    def span(prefix):
        boxes = [b for name, b in walls.items() if name.startswith(prefix)]
        return (min(b[0] for b in boxes), max(b[2] for b in boxes),
                min(b[1] for b in boxes), max(b[3] for b in boxes))

    left = span("front_divider_left") + span("rear_divider_left")
    right = span("front_divider_right") + span("rear_divider_right")
    left_x0, left_x1 = min(left[0], left[4]), max(left[1], left[5])
    right_x0, right_x1 = min(right[0], right[4]), max(right[1], right[5])
    rear_y = min(span("rear_divider_left")[2], span("rear_divider_right")[2])
    front_y = max(span("front_divider_left")[3], span("front_divider_right")[3])

    def band(x):
        if x < left_x0:
            return "1"
        if left_x1 < x < right_x0:
            return "2"
        if x > right_x1:
            return "3"
        return None

    rooms = {f"{s}{b}": set() for s in "BF" for b in "123"}
    doors = {name: set() for name in rooms}
    for c in grid_cells:
        x, y = center_in_arena(c)
        b = band(x)
        if b is None:
            continue
        one_wide = (c[0] + 1, c[1]) not in grid_cells and (c[0] - 1, c[1]) not in grid_cells
        side = "B" if y > (rear_y + front_y) / 2 else "F"
        threshold = rear_y if side == "B" else front_y
        if one_wide and abs(y - threshold) <= DOOR_DEPTH_M:
            doors[side + b].add(c)
        elif (side == "B" and y > rear_y) or (side == "F" and y < front_y):
            rooms[side + b].add(c)
    return ({k: frozenset(v) for k, v in rooms.items()},
            {k: frozenset(v) for k, v in doors.items()})


def build_grid(map_yaml: Path = DEFAULT_MAP, tx: float | None = None, ty: float | None = None,
               theta: float = 0.0, r_wall: float = R_WALL_M,
               arena_json: Path | None = None, map_label: str | None = None) -> ArenaGrid:
    """tx, ty default to the YAML origin (the θ = 0 simulation map).

    A cell is kept when its centre lies on the map image, has index >= 0 and is
    at least r_wall from every non-free pixel; an edge is kept when the whole
    segment between the two centres is. V_main is the largest connected part.
    """
    map_yaml = Path(map_yaml)
    info = _read_map(map_yaml)
    if info["origin_yaw"] != 0:
        raise ValueError("Maps with a rotated YAML origin are not supported; use theta instead")
    res, (ox, oy) = info["resolution"], info["origin"]
    tx = ox if tx is None else tx
    ty = oy if ty is None else ty
    squares = blocked_squares(info["image"], res, (ox, oy))
    height_px, width_px = info["image"].shape
    map_x1, map_y1 = ox + width_px * res, oy + height_px * res

    meta_shape = (0, 0)
    probe = ArenaGrid(GridMeta(str(map_yaml), info["sha256"], tx, ty, theta, meta_shape,
                               r_wall=r_wall), frozenset(), frozenset(), {}, {}, {}, {})

    def to_map(c: Cell):
        return probe.to_map(probe.center(c))

    # candidate cells: every cell whose centre lands on the image
    corners = [probe.from_map(p) for p in ((ox, oy), (map_x1, oy), (ox, map_y1), (map_x1, map_y1))]
    i_max = math.ceil(max(u for u, _ in corners) / CELL_M)
    j_max = math.ceil(max(v for _, v in corners) / CELL_M)
    candidates = []
    for i in range(0, i_max + 1):
        for j in range(0, j_max + 1):
            x, y = to_map((i, j))
            if ox <= x < map_x1 and oy <= y < map_y1:
                candidates.append((i, j))

    free = {c for c in candidates
            if segment_to_pixel_squares_distance(to_map(c), to_map(c), squares) >= r_wall - EPS}
    edges, clearance = set(), {}
    for c in sorted(free):
        for n in ((c[0] + 1, c[1]), (c[0], c[1] + 1)):
            if n in free:
                value = segment_to_pixel_squares_distance(to_map(c), to_map(n), squares)
                if value >= r_wall - EPS:
                    edges.add(_edge(c, n))
                    clearance[_edge(c, n)] = float(value)

    main = frozenset(_components(free, edges)[0]) if free else frozenset()
    main_edges = frozenset(e for e in edges if e[0] in main)
    shape = (max(c[0] for c in main) + 1, max(c[1] for c in main) + 1) if main else (0, 0)
    meta = GridMeta(map_label or str(map_yaml), info["sha256"], tx, ty, theta, shape, r_wall=r_wall)
    rooms, doors = ({}, {})
    if arena_json is not None:
        rooms, doors = _rooms(main, lambda c: probe.to_map(probe.center(c)), Path(arena_json))
    return ArenaGrid(meta, main, main_edges, {e: clearance[e] for e in main_edges},
                     rooms, doors, _all_pairs(main, main_edges))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--arena", type=Path, default=DEFAULT_ARENA)
    parser.add_argument("--r-wall", type=float, default=R_WALL_M)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    label = Path(os.path.relpath(args.map, LAB8))
    grid = build_grid(args.map, r_wall=args.r_wall, arena_json=args.arena, map_label=str(label))
    grid.save(args.out)
    print(json.dumps(grid.report(), indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
