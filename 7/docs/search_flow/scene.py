"""The SIM arena and an offline replay of the blind search, for the figures.

Everything is computed by the real functions in ``blind/`` (grid.py, coverage.py,
room_geometry.py). Only the map and the robot are stand-ins:

* the map is rasterised from ``config/static/arena.json`` in the arena frame
  (x right, y to the rear, as in maps/search.svg), so walls are axis-aligned in
  the figures; the algorithms do not care which frame the map is in;
* the replay follows blind/tests/test_offline.py (``SearchTests.run_search``):
  the LiDAR reveals the map as the robot moves, a simple camera model decides
  when a sign is sighted, and paths are shortest paths on the costmap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "blind"))

from coverage import CameraCoverage, CoverageSettings, next_room_look  # noqa: E402
from grid import Grid, inflate, line_of_sight, passable  # noqa: E402
from room_geometry import park_pose, room_box, room_profile, view_pose  # noqa: E402

CFG = yaml.safe_load((LAB / "blind/config.yaml").read_text())
GEOM = json.loads((LAB / "config/static/arena.json").read_text())
TASK = yaml.safe_load((LAB / "config/static/sim_task.yaml").read_text())
W, H = (float(v) for v in GEOM["arena_size_m"])
RES = float(GEOM["map"]["resolution_m"])
PAD = float(GEOM["map"]["padding_m"])
WALLS = [w["bounds_m"] for w in GEOM["walls"]]

FRUIT_ZH = {"banana": "香蕉", "apple": "苹果", "strawberry": "草莓"}
TARGET = yaml.safe_load((LAB / "config/sim_mission.yaml").read_text()).get("target_fruit", "banana")

SETTINGS = CoverageSettings(**{k: v for k, v in CFG["coverage"].items()
                               if k in CoverageSettings.__dataclass_fields__})
ROOM = CFG["room"]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def arena_grid() -> Grid:
    """Same raster policy as maps/arena.pgm: a cell is occupied if it touches a wall."""
    nx = int(math.ceil((W + 2 * PAD) / RES))
    ny = int(math.ceil((H + 2 * PAD) / RES))
    x0 = -PAD + np.arange(nx) * RES          # cell lower-left corners
    y0 = -PAD + np.arange(ny) * RES
    X0, Y0 = np.meshgrid(x0, y0)
    data = np.full((ny, nx), -1, dtype=np.int16)
    cx, cy = X0 + RES / 2, Y0 + RES / 2
    data[(cx > 0) & (cx < W) & (cy > 0) & (cy < H)] = 0
    for bx0, by0, bx1, by1 in WALLS:
        touch = (X0 <= bx1) & (X0 + RES >= bx0) & (Y0 <= by1) & (Y0 + RES >= by0)
        data[touch] = 100
    return Grid(data, RES, -PAD, -PAD)


TRUTH = arena_grid()
TRUTH_COST = inflate(TRUTH)


@dataclass
class Sign:
    station: str
    mid: int
    fruit: str
    xy: np.ndarray
    facing: np.ndarray

    @property
    def label(self):
        return f"{self.station} {FRUIT_ZH[self.fruit]}"


def signs() -> dict:
    out = {}
    for station, spec in TASK["markers"]["placements"].items():
        yaw = spec["facing_yaw_arena_rad"]
        out[spec["id"]] = Sign(station, spec["id"], TASK["marker_id_to_fruit"][spec["id"]],
                               np.array(spec["position_arena_m"][:2], float),
                               np.array([math.cos(yaw), math.sin(yaw)]))
    return out


SIGNS = signs()
START = tuple(TASK["start"]["pose_arena"])


def sees_sign(grid, pose, sign: Sign, hfov=math.pi / 3, max_range=3.0, max_view_deg=60.0):
    """Stand-in camera (as in test_offline.py): in view, in range, unobstructed, frontal enough."""
    x, y, yaw = pose
    d = sign.xy - np.array([x, y])
    dist = float(np.linalg.norm(d))
    bearing = wrap(math.atan2(d[1], d[0]) - yaw)
    view = math.degrees(math.acos(np.clip(np.dot(-d / dist, sign.facing), -1, 1)))
    return (dist <= max_range and abs(bearing) <= 0.5 * hfov - math.radians(5)
            and view <= max_view_deg and line_of_sight(grid, (x, y), sign.xy))


class LiveMap:
    """Only cells the LiDAR (3.5 m) has swept are known, as SLAM builds them.

    0.25 deg rays stand in for SLAM accumulating many 1 deg scans while the robot moves."""
    LIDAR_RANGE = 3.5
    ANGLES = np.radians(np.arange(0.0, 360.0, 0.25))

    def __init__(self):
        self.known = np.zeros(TRUTH.data.shape, dtype=bool)
        self._grid = self._cost = None

    def scan(self, x, y):
        t = TRUTH
        r = np.arange(t.resolution / 2, self.LIDAR_RANGE + 1e-9, t.resolution / 2)
        ix, iy = t.to_cell(x + np.cos(self.ANGLES)[:, None] * r, y + np.sin(self.ANGLES)[:, None] * r)
        inside = t.inside(ix, iy)
        vals = np.full(ix.shape, -1, dtype=np.int16)
        vals[inside] = t.data[iy[inside], ix[inside]]
        block = (vals >= t.occupied_threshold) | (vals < 0)
        first = np.where(block.any(axis=1), block.argmax(axis=1), len(r) - 1)
        swept = (np.arange(len(r))[None, :] <= first[:, None]) & inside & (vals >= 0)
        if not self.known[iy[swept], ix[swept]].all():
            self.known[iy[swept], ix[swept]] = True
            self._grid = self._cost = None

    @property
    def grid(self):
        if self._grid is None:
            self._grid = Grid(np.where(self.known, TRUTH.data, -1).astype(np.int16), RES,
                              TRUTH.origin_x, TRUTH.origin_y)
        return self._grid

    @property
    def costmap(self):
        if self._cost is None:
            self._cost = inflate(self.grid)
        return self._cost


def shortest_path(costmap: Grid, a, b):
    """8-connected A* on passable costmap cells, cost-weighted; list of (x, y)."""
    ok = passable(costmap)
    sx, sy = (int(v) for v in costmap.to_cell(*a))
    gx, gy = (int(v) for v in costmap.to_cell(*b))
    if not (ok[sy, sx] and ok[gy, gx]):
        return [tuple(a), tuple(b)]
    cost = 1.0 + costmap.data.astype(float) / 25.0
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    g = {(sx, sy): 0.0}
    parent = {}
    heap = [(0.0, sx, sy)]
    while heap:
        _, x, y = heapq.heappop(heap)
        if (x, y) == (gx, gy):
            break
        for dx, dy, step in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < costmap.width and 0 <= ny < costmap.height and ok[ny, nx]):
                continue
            new = g[(x, y)] + step * cost[ny, nx]
            if new < g.get((nx, ny), math.inf):
                g[(nx, ny)] = new
                parent[(nx, ny)] = (x, y)
                heapq.heappush(heap, (new + math.hypot(gx - nx, gy - ny), nx, ny))
    if (gx, gy) not in parent:
        return [tuple(a), tuple(b)]
    cells = [(gx, gy)]
    while cells[-1] != (sx, sy):
        cells.append(parent[cells[-1]])
    cells.reverse()
    pts = [tuple(a)] + [tuple(float(v) for v in costmap.to_world(cx, cy)) for cx, cy in cells[1:-1]] + [tuple(b)]
    # thin to about 0.15 m spacing and smooth a little for drawing
    keep = [pts[0]]
    for p in pts[1:-1]:
        if math.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) >= 0.15:
            keep.append(p)
    keep.append(pts[-1])
    return keep


@dataclass
class Stop:
    kind: str                 # "room", "safety-net/outside", "safety-net/inside", "confirm", "park"
    goal: tuple               # planned (x, y, yaw)
    reached: tuple            # where the robot ended (interrupted early or at the goal)
    path: list                # (x, y) driven
    gain: float = 0.0
    sign: int | None = None   # confirm/park: marker id
    interrupted_by: int | None = None


@dataclass
class Replay:
    stops: list = field(default_factory=list)
    confirmed: dict = field(default_factory=dict)     # mid -> view pose
    profiles: dict = field(default_factory=dict)      # mid -> RoomProfile at confirmation
    boxes: dict = field(default_factory=dict)         # mid -> RoomBox
    snapshots: dict = field(default_factory=dict)     # name -> (grid, costmap, coverage, pose, confirmed)


def replay(max_stops=30) -> Replay:
    live = LiveMap()
    coverage = CameraCoverage(RES, SETTINGS)
    out = Replay()
    sighted = set()
    pose = START

    def look(p):
        live.scan(p[0], p[1])
        coverage.mark(live.grid, *p)
        new = None
        for mid, s in SIGNS.items():
            if mid not in sighted and sees_sign(TRUTH, p, s):
                sighted.add(mid)
                new = mid
        return new

    def turn(x, y, yaw0, yaw1, interrupt):
        d = wrap(yaw1 - yaw0)
        for k in range(1, int(abs(d) / math.radians(15)) + 1):
            yaw = yaw0 + math.copysign(k * math.radians(15), d)
            hit = look((x, y, yaw))
            if hit is not None and interrupt:
                return (x, y, yaw), hit
        hit = look((x, y, yaw1))
        return None, (hit if interrupt else None)

    def drive(goal, interrupt):
        """Turn toward the path, follow it, turn to the goal yaw; a new sighting stops it."""
        nonlocal pose
        path = shortest_path(live.costmap, pose[:2], goal[:2])
        driven = [pose[:2]]
        yaw = pose[2]
        for a, b in zip(path[:-1], path[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg < 1e-6:
                continue
            heading = math.atan2(b[1] - a[1], b[0] - a[0])
            stop, hit = turn(a[0], a[1], yaw, heading, interrupt)
            if stop:
                pose = stop
                return driven, hit
            yaw = heading
            hit = look((b[0], b[1], heading))
            driven.append(b)
            if hit is not None and interrupt:
                pose = (b[0], b[1], heading)
                return driven, hit
        stop, hit = turn(goal[0], goal[1], yaw, goal[2], interrupt)
        pose = stop or tuple(goal)
        return driven, hit

    for k in range(24):   # start: a full spin (four quarter turns)
        look((START[0], START[1], START[2] + k * math.pi / 12))
    out.snapshots["after_spin"] = (live.grid, live.costmap, coverage.snapshot(), pose, {})

    inspected = []
    while len(out.confirmed) < len(SIGNS) and len(out.stops) < max_stops:
        pending = [m for m in sighted if m not in out.confirmed]
        if pending:
            mid = min(pending, key=lambda m: np.linalg.norm(SIGNS[m].xy - np.array(pose[:2])))
            s = SIGNS[mid]
            out.snapshots.setdefault(f"confirm_{mid}", (live.grid, live.costmap, coverage.snapshot(), pose,
                                                         dict(out.boxes)))
            profile = room_profile(live.grid, s.xy, s.facing, side_cap=ROOM["side_cap"])
            view = view_pose(live.grid, live.costmap, profile, outside_margin=ROOM["outside_margin"],
                             min_outside=ROOM["min_outside"], max_outside=ROOM["max_outside"],
                             max_view_angle_deg=ROOM["max_view_angle_deg"], max_cost=ROOM["view_max_cost"])
            driven, _ = drive(view, interrupt=False)
            out.stops.append(Stop("confirm", view, pose, driven, sign=mid))
            out.confirmed[mid] = view
            out.profiles[mid] = profile
            box = room_box(profile)
            if box is not None:
                out.boxes[mid] = box
            continue
        sign_axes = [(SIGNS[m].xy, SIGNS[m].facing) for m in out.confirmed]
        room = next_room_look(coverage, live.grid, live.costmap, pose[:2], inspected, signs=sign_axes)
        if room is not None:
            out.snapshots.setdefault("room_look", (live.grid, live.costmap, coverage.snapshot(), pose,
                                                   dict(out.boxes)))
            inspected.append(room.centroid)
            goal, kind, gain = (room.x, room.y, room.yaw), "room", room.gain
        else:
            nxt = coverage.next_view(live.grid, live.costmap, pose[:2], mode="all", signs=sign_axes,
                                     room_boxes=list(out.boxes.values()))
            if nxt is None:
                break
            out.snapshots.setdefault("safety_net", (live.grid, live.costmap, coverage.snapshot(), pose,
                                                    dict(out.boxes)))
            goal, kind, gain = nxt[:3], f"safety-net/{nxt[5]}", nxt[3]
        out.snapshots[f"stop_{len(out.stops) + 1}"] = (live.grid, live.costmap, coverage.snapshot(), pose,
                                                        dict(out.boxes))
        driven, hit = drive(goal, interrupt=True)
        out.stops.append(Stop(kind, goal, pose, driven, gain, interrupted_by=hit))

    out.snapshots["end"] = (live.grid, live.costmap, coverage.snapshot(), pose, dict(out.boxes))
    # PARK: back to the target's entrance, then into the room (full map by now)
    target = next(m for m, s in SIGNS.items() if s.fruit == TARGET)
    if target in out.confirmed:
        s = SIGNS[target]
        view = out.confirmed[target]
        driven, _ = drive(view, interrupt=False)
        out.stops.append(Stop("return", view, pose, driven, sign=target))
        profile = room_profile(live.grid, s.xy, s.facing, side_cap=ROOM["side_cap"])
        park, _ = park_pose(live.grid, live.costmap, profile, view,
                            back_clearance=ROOM["back_clearance"], door_clearance=ROOM["door_clearance"],
                            side_clearance=ROOM["side_clearance"])
        driven, _ = drive(park, interrupt=False)
        out.stops.append(Stop("park", park, pose, driven, sign=target))
    return out


if __name__ == "__main__":
    r = replay()
    for i, s in enumerate(r.stops, 1):
        extra = f" sign {SIGNS[s.sign].label}" if s.sign else ""
        intr = f" interrupted by {SIGNS[s.interrupted_by].label}" if s.interrupted_by else ""
        print(f"{i:2d} {s.kind:20s} goal ({s.goal[0]:.2f},{s.goal[1]:.2f}) "
              f"reached ({s.reached[0]:.2f},{s.reached[1]:.2f}) gain {s.gain:.0f}{extra}{intr}")
    print("snapshots:", list(r.snapshots))
