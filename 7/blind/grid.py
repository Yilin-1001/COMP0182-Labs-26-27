"""Occupancy-grid helpers for the blind search (numpy and OpenCV only, no ROS).

Conventions
-----------
``Grid.data`` is indexed ``[row, col]`` = ``[iy, ix]``, row 0 at the map origin
(the same layout as ``nav_msgs/OccupancyGrid``). Values: ``-1`` unknown,
``0..100`` occupancy probability (SLAM map) or scaled cost (Nav2 costmap).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Grid:
    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float
    occupied_threshold: int = 65
    free_threshold: int = 25
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # construction
    @classmethod
    def from_msg(cls, msg, **kwargs) -> "Grid":
        info = msg.info
        q = info.origin.orientation
        if abs(2.0 * math.atan2(q.z, q.w)) > 1e-3:
            raise ValueError("Rotated occupancy-grid origins are not supported")
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        return cls(data, float(info.resolution), float(info.origin.position.x),
                   float(info.origin.position.y), **kwargs)

    @classmethod
    def from_map_yaml(cls, yaml_path: str | Path) -> "Grid":
        """Load a ROS map_server PGM (trinary) as an occupancy grid."""
        import yaml  # rusty-linter: ignore

        yaml_path = Path(yaml_path)
        meta = yaml.safe_load(yaml_path.read_text())
        image = cv2.imread(str(yaml_path.parent / meta["image"]), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(meta["image"])
        occupancy = (255 - image.astype(np.float32)) / 255.0  # negate: 0 = black = occupied
        data = np.full(image.shape, -1, dtype=np.int16)
        data[occupancy > meta["occupied_thresh"]] = 100
        data[occupancy < meta["free_thresh"]] = 0
        # PGM row 0 is the top of the image (largest y); OccupancyGrid row 0 is the origin
        return cls(np.flipud(data).copy(), float(meta["resolution"]),
                   float(meta["origin"][0]), float(meta["origin"][1]))

    # geometry
    @property
    def width(self) -> int:
        return self.data.shape[1]

    @property
    def height(self) -> int:
        return self.data.shape[0]

    def to_cell(self, x, y):
        ix = np.floor((np.asarray(x) - self.origin_x) / self.resolution).astype(np.int64)
        iy = np.floor((np.asarray(y) - self.origin_y) / self.resolution).astype(np.int64)
        return ix, iy

    def to_world(self, ix, iy):
        return (self.origin_x + (np.asarray(ix) + 0.5) * self.resolution,
                self.origin_y + (np.asarray(iy) + 0.5) * self.resolution)

    def inside(self, ix, iy):
        return (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)

    def values(self, x, y):
        """Cell values at world points; outside the grid counts as unknown (-1)."""
        ix, iy = self.to_cell(x, y)
        inside = self.inside(ix, iy)
        out = np.full(np.shape(ix), -1, dtype=np.int16)
        out[inside] = self.data[iy[inside], ix[inside]]
        return out

    def value(self, x: float, y: float) -> int:
        return int(self.values(np.array([x]), np.array([y]))[0])

    # masks (cached: a Grid is immutable once built)
    def _cached(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    @property
    def occupied(self) -> np.ndarray:
        return self._cached("occupied", lambda: self.data >= self.occupied_threshold)

    @property
    def free(self) -> np.ndarray:
        return self._cached("free", lambda: (self.data >= 0) & (self.data <= self.free_threshold))

    @property
    def unknown(self) -> np.ndarray:
        return self._cached("unknown", lambda: self.data < 0)

    @property
    def faces(self) -> np.ndarray:
        """Occupied cells touching known free space: the wall surfaces a camera can see."""
        def build():
            near_free = cv2.dilate(self.free.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            return self.occupied & near_free
        return self._cached("faces", build)

    @property
    def normal_field(self):
        """(nx, ny): direction away from walls, from the blurred occupancy gradient."""
        def build():
            blurred = cv2.GaussianBlur(self.occupied.astype(np.float32), (0, 0), 1.5)
            gy, gx = np.gradient(blurred)
            return -gx, -gy
        return self._cached("normals", build)

    def is_free(self, x: float, y: float) -> bool:
        v = self.value(x, y)
        return 0 <= v <= self.free_threshold


def cast_rays(grid: Grid, x: float, y: float, angles, max_range: float, step: float | None = None):
    """March rays from (x, y) until the first occupied or unknown cell.

    Returns arrays per ray: ``dist`` (m), ``kind`` (0 reached max range,
    1 occupied, 2 unknown/outside), the hit cell ``ix, iy`` and the last
    free sample point ``bx, by`` just before the hit (for wall normals).
    """
    angles = np.asarray(angles, dtype=np.float64)
    step = step or grid.resolution * 0.5
    r = np.arange(step, max_range + 1e-9, step)
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    px, py = x + cos * r, y + sin * r
    ix, iy = grid.to_cell(px, py)
    inside = grid.inside(ix, iy)
    vals = np.full(ix.shape, -1, dtype=np.int16)
    vals[inside] = grid.data[iy[inside], ix[inside]]
    occupied = vals >= grid.occupied_threshold
    unknown = vals < 0
    block = occupied | unknown
    any_block = block.any(axis=1)
    first = np.where(any_block, block.argmax(axis=1), len(r) - 1)
    rows = np.arange(len(angles))
    kind = np.where(any_block, np.where(occupied[rows, first], 1, 2), 0)
    before = np.maximum(first - 1, 0)
    return (r[first], kind, ix[rows, first], iy[rows, first],
            px[rows, before], py[rows, before])


def incidence_cos(grid: Grid, bx, by, angles):
    """Cosine between each ray's reverse direction and the wall normal near its hit.

    1 means the camera looks straight at the wall; 0 means a grazing view.
    """
    nx_field, ny_field = grid.normal_field
    ix, iy = grid.to_cell(bx, by)
    ix = np.clip(ix, 0, grid.width - 1)
    iy = np.clip(iy, 0, grid.height - 1)
    nx, ny = nx_field[iy, ix], ny_field[iy, ix]
    norm = np.hypot(nx, ny)
    norm[norm < 1e-6] = np.inf
    return -(nx * np.cos(angles) + ny * np.sin(angles)) / norm


def line_of_sight(grid: Grid, a, b, stop_short: float = 0.12, unknown_blocks: bool = False) -> bool:
    """True when no occupied cell lies on the segment a -> b (ignoring its last stop_short m).

    unknown_blocks: unmapped cells block the view too (a wall the LiDAR has not seen yet,
    e.g. one hidden behind another, is unknown space, not open floor)."""
    ax, ay = a
    bx, by = b
    length = math.hypot(bx - ax, by - ay) - stop_short
    if length <= 0:
        return True
    n = max(2, int(length / (grid.resolution * 0.5)))
    t = np.linspace(0.0, length, n) / (length + stop_short)
    vals = grid.values(ax + (bx - ax) * t, ay + (by - ay) * t)
    if unknown_blocks and bool(np.any(vals < 0)):
        return False
    return not bool(np.any(vals >= grid.occupied_threshold))


def on_wall(grid: Grid, x: float, y: float, radius: float = 0.1) -> bool:
    """A mapped wall cell lies within radius of (x, y)."""
    ix, iy = grid.to_cell(x, y)
    r = int(math.ceil(radius / grid.resolution))
    x0, x1 = max(0, int(ix) - r), min(grid.width, int(ix) + r + 1)
    y0, y1 = max(0, int(iy) - r), min(grid.height, int(iy) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    cy, cx = np.nonzero(grid.occupied[y0:y1, x0:x1])
    if not len(cx):
        return False
    wx, wy = grid.to_world(cx + x0, cy + y0)
    return bool(np.min(np.hypot(wx - x, wy - y)) <= radius)


def wall_facing(grid: Grid, x: float, y: float, toward, radius: float = 0.25):
    """Unit normal of the wall surface near (x, y), pointing to the side of ``toward``.

    Fits a line (PCA) through the wall-face cells within ``radius``.
    Returns None when too few face cells are nearby.
    """
    ix, iy = grid.to_cell(x, y)
    r = int(math.ceil(radius / grid.resolution))
    x0, x1 = max(0, int(ix) - r), min(grid.width, int(ix) + r + 1)
    y0, y1 = max(0, int(iy) - r), min(grid.height, int(iy) + r + 1)
    sub = grid.faces[y0:y1, x0:x1]
    cy, cx = np.nonzero(sub)
    if len(cx) < 4:
        return None
    wx, wy = grid.to_world(cx + x0, cy + y0)
    keep = np.hypot(wx - x, wy - y) <= radius
    wx, wy = wx[keep], wy[keep]
    if len(wx) < 4:
        return None
    pts = np.stack([wx - wx.mean(), wy - wy.mean()], axis=1)
    _, s, vt = np.linalg.svd(pts, full_matrices=False)
    if s[0] < 1e-6 or s[1] / s[0] > 0.6:  # not line-like (e.g. a corner)
        return None
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    if np.dot(normal, np.asarray(toward) - np.array([wx.mean(), wy.mean()])) < 0:
        normal = -normal
    return normal


def inflate(grid: Grid, inscribed: float = 0.15, radius: float = 0.55,
            scaling: float = 3.0) -> Grid:
    """Approximate Nav2's global costmap (as an OccupancyGrid) from a map.

    Used for offline tests; on the robot the live /global_costmap is used.
    """
    not_occupied = (~grid.occupied).astype(np.uint8)
    distance = cv2.distanceTransform(not_occupied, cv2.DIST_L2, 5) * grid.resolution
    cost = np.zeros(grid.data.shape, dtype=np.float64)
    band = (distance > inscribed) & (distance <= radius)
    cost[band] = 252.0 * np.exp(-scaling * (distance[band] - inscribed))
    cost[distance <= inscribed] = 253
    cost[grid.occupied] = 254
    cost[grid.unknown] = 255
    cost = cost.astype(np.int64)
    out = np.where(cost == 0, 0, 1 + (97 * (cost - 1)) // 251).astype(np.int16)
    out[cost == 253] = 99
    out[cost == 254] = 100
    out[cost == 255] = -1
    return Grid(out, grid.resolution, grid.origin_x, grid.origin_y,
                occupied_threshold=99, free_threshold=98)


def passable(costmap: Grid) -> np.ndarray:
    """Cells the course A* may enter: known and below the inscribed cost (253 -> 99)."""
    return (costmap.data >= 0) & (costmap.data < 99)


def reachable_mask(costmap: Grid, x: float, y: float, snap_radius: float = 0.35):
    """Passable cells 4-connected to the robot (the A* uses four-connected moves)."""
    ok = passable(costmap).astype(np.uint8)
    count, labels = cv2.connectedComponents(ok, connectivity=4)
    ix, iy = costmap.to_cell(x, y)
    r = int(math.ceil(snap_radius / costmap.resolution))
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            cx, cy = int(ix) + dx, int(iy) + dy
            if 0 <= cx < costmap.width and 0 <= cy < costmap.height and ok[cy, cx]:
                d = dx * dx + dy * dy
                if best is None or d < best[0]:
                    best = (d, labels[cy, cx])
    if best is None:
        return np.zeros(ok.shape, dtype=bool)
    return labels == best[1]


def escape_target(costmap: Grid, x: float, y: float, max_radius: float = 1.0,
                  margin_cells: int = 1, min_area_cells: int = 40):
    """Nearest map point the course A* accepts as a start, for a robot stuck near a wall.

    The A* refuses a start whose cell is at or above the inscribed cost (253 -> 99):
    within body radius + clearance of a wall. The point returned is passable with
    margin_cells of passable cells around it (the costmap moves as the LiDAR redraws the
    wall) and lies in a passable region of at least min_area_cells (not a pocket between
    a wall and a scan speckle). None if there is no such point within max_radius.
    """
    ok = passable(costmap).astype(np.uint8)
    deep = cv2.erode(ok, np.ones((3, 3), np.uint8), iterations=margin_cells) > 0 if margin_cells else ok > 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ok, connectivity=4)
    big = stats[:, cv2.CC_STAT_AREA] >= min_area_cells
    big[0] = False  # label 0: the blocked cells
    candidates = deep & big[labels] & (ok > 0)
    ix, iy = costmap.to_cell(x, y)
    r = int(math.ceil(max_radius / costmap.resolution))
    x0, x1 = max(0, int(ix) - r), min(costmap.width, int(ix) + r + 1)
    y0, y1 = max(0, int(iy) - r), min(costmap.height, int(iy) + r + 1)
    window = candidates[y0:y1, x0:x1]
    if not window.any():
        return None
    cy, cx = np.nonzero(window)
    wx, wy = costmap.to_world(cx + x0, cy + y0)
    d = np.hypot(wx - x, wy - y)
    k = int(np.argmin(d))
    if d[k] > max_radius:
        return None
    return float(wx[k]), float(wy[k])
