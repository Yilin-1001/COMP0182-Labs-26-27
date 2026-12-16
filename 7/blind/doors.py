"""Door-midpoint search: find the doorways on the live map and look through each one.

A doorway is a short gap J1 J2 between two walls (min_width..max_width) whose free
space widens on at least one side: a cross-section deeper inside a narrow room is
just as short, but neither of its sides opens up, so it is not a door.

Which side is the room: cut the free space along J1 J2 and flood each side. The room
side is closed by walls; the corridor side runs on into a larger open area or into
space the LiDAR has not mapped yet. That holds from wherever the robot started, also
deep inside a room with the corridor still unmapped: there the room is closed and the
corridor side touches unknown space. A door whose sides cannot be told apart yet (both
open and about the same size) is left for a later map.

Look: stand on the corridor side at M + d * n (M the door midpoint, n the unit normal
of J1 J2 pointing out of the room) facing -n, straight through the door at the room's
back wall, where its sign hangs.

Turn: with no door left to look through, the robot drives into each room whose sign is
missing, to its roomiest spot, and turns round there in steps, standing still at each
(next_room_turn, turn_around). Only then the safety net takes over.

Exit: a robot on the room side of a door with no door left to look through first
drives out through that door to its corridor-side stop, facing the corridor, so the
LiDAR maps the corridor and its doors. A robot the safety net sent into the room does not,
while that room still has a view worth making (room_unfinished).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from coverage import camera_xy, sign_fits
from grid import Grid, cast_rays, line_of_sight, reachable_mask


@dataclass
class DoorSettings:
    min_width: float = 0.3          # jamb-to-jamb (wall cell centres), metres
    max_width: float = 0.7          # below the narrowest corridor
    probe: float = 0.15             # side test this far from the door line
    open_jump: float = 0.15         # a side "opens" when its width exceeds the door's by this
    ray_step_deg: float = 4.0       # jamb search
    cluster_radius: float = 0.35    # candidates this close are the same door
    closed_fraction: float = 0.15   # a side is closed when at most this share of its edge is unmapped
    room_max_area: float = 1.2      # m^2: a bigger closed side is the explored arena, not a room
    room_max_depth: float = 1.2     # m: no room floor is further than this from its door line
    depth_margin: float = 0.3       # both sides open: the corridor side reaches this much further
    area_ratio: float = 2.0         # both sides closed: the room side must be this much smaller
    room_min_area: float = 0.2      # m^2: a closed room side smaller than this is a niche
    room_min_depth: float = 0.25    # m: walls this close behind the line, or less room floor than its square: a corner
    view_distances: tuple = (0.40, 0.46, 0.32, 0.26, 0.56)  # corridor-side stop from M, tried in order
    view_max_cost: int = 53         # 0..98 global costmap cost at the stop
    match_radius: float = 0.22      # same door across map updates (midpoint distance)
    min_gain: float = 2.5           # rays of unseen room wall / unknown room space worth a look
    stay_min_gain: float = 10.0     # no exit from a room the safety net entered while a view there has this gain


@dataclass
class Door:
    j1: np.ndarray
    j2: np.ndarray
    mid: np.ndarray
    out: np.ndarray                 # unit normal from the room to the corridor
    width: float
    room: np.ndarray = field(repr=False)   # bool mask: free cells on the room side
    room_area: float = 0.0
    side: str = ""                  # how the room side was decided

    @property
    def key(self):
        return (float(self.mid[0]), float(self.mid[1]))


@dataclass
class DoorLook:
    x: float
    y: float
    yaw: float
    gain: float
    score: float
    door: Door
    kind: str = "door"              # "door": look into the room; "exit": leave it

    @property
    def centroid(self):             # explore_pass keys rooms by this
        return self.door.key


def _jamb_pairs(grid: Grid, s: DoorSettings):
    """(p, q) wall-cell centres with only free cells between them, min..max_width apart."""
    cy, cx = np.nonzero(grid.faces)
    if not len(cx):
        return np.empty((0, 2)), np.empty((0, 2))
    px, py = grid.to_world(cx, cy)
    res = grid.resolution
    angles = np.radians(np.arange(0.0, 360.0, s.ray_step_deg))
    r = np.arange(0.5 * res, s.max_width + res, 0.5 * res)
    dx, dy = np.cos(angles), np.sin(angles)
    # [face, angle, sample]
    sx = px[:, None, None] + dx[None, :, None] * r[None, None, :]
    sy = py[:, None, None] + dy[None, :, None] * r[None, None, :]
    ix, iy = grid.to_cell(sx, sy)
    inside = grid.inside(ix, iy)
    vals = np.full(ix.shape, -1, dtype=np.int16)
    vals[inside] = grid.data[iy[inside], ix[inside]]
    occupied = vals >= grid.occupied_threshold
    free = (vals >= 0) & (vals <= grid.free_threshold)
    # leave the start cell's own wall within about one cell, then run through free cells
    i0 = np.argmax(~occupied, axis=2)
    left_wall = (~occupied).any(axis=2) & (r[i0] <= 1.6 * res)
    after = np.arange(len(r))[None, None, :] >= i0[..., None]
    i1 = np.argmax(after & ~free, axis=2)
    ended = (after & ~free).any(axis=2)
    f, a = np.nonzero(left_wall & ended)
    i1 = i1[f, a]
    hit = occupied[f, a, i1]
    f, a, i1 = f[hit], a[hit], i1[hit]
    qx, qy = grid.to_world(ix[f, a, i1], iy[f, a, i1])
    p = np.stack([px[f], py[f]], axis=1)
    q = np.stack([qx, qy], axis=1)
    length = np.hypot(*(q - p).T)
    keep = (length >= s.min_width) & (length <= s.max_width)
    p, q = p[keep], q[keep]
    if not len(p):
        return p, q
    # each pair once
    a_first = (p[:, 0] < q[:, 0]) | ((p[:, 0] == q[:, 0]) & (p[:, 1] <= q[:, 1]))
    key = np.where(a_first[:, None], np.round(np.concatenate([p, q], 1) / res),
                   np.round(np.concatenate([q, p], 1) / res)).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return p[first], q[first]


def _cross_width(grid: Grid, point, u, cap):
    """Free width through point along +-u (cap when a side runs that far), or 0 off free space."""
    if not grid.is_free(*point):
        return 0.0
    angle = math.atan2(u[1], u[0])
    dist, kind, *_ = cast_rays(grid, point[0], point[1], [angle, angle + math.pi], cap)
    return float(sum(cap if k == 0 else d for d, k in zip(dist, kind)))


def _candidates(grid: Grid, s: DoorSettings):
    """Door-like jamb pairs: (p, q, mid, u, opening side normal or None, width)."""
    p, q = _jamb_pairs(grid, s)
    out = []
    cap = s.max_width + 2 * s.open_jump
    for a, b in zip(p, q):
        mid = 0.5 * (a + b)
        if not grid.is_free(*mid):
            continue
        width = float(np.hypot(*(b - a)))
        u = (b - a) / width
        n = np.array([-u[1], u[0]])
        opens = [_cross_width(grid, mid + sign * s.probe * n, u, cap) > width + s.open_jump
                 for sign in (1.0, -1.0)]
        if not any(opens):
            continue  # a cross-section inside a narrow room or passage
        side = None if all(opens) else (n if opens[0] else -n)
        out.append((a, b, mid, u, side, width))
    return out


def _clusters(cands, s: DoorSettings):
    """Candidates grouped by door: seeded by the shortest, members within cluster_radius."""
    groups = []
    for c in sorted(cands, key=lambda c: c[5]):
        for g in groups:
            if np.hypot(*(c[2] - g[0][2])) < s.cluster_radius:
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


@dataclass
class _Side:
    out: np.ndarray       # unit normal pointing away from this side (towards the other)
    region: np.ndarray    # its free cells
    area: float           # m^2
    depth: float          # m: furthest free cell from the door line
    open_fraction: float  # share of its boundary that is unmapped space


def _sides(grid: Grid, a, b, mid, u, s: DoorSettings):
    """The free space on both sides of the door line, cut along it; None if they meet elsewhere."""
    res = grid.resolution
    free = grid.free.astype(np.uint8)
    cut = np.zeros_like(free)
    (ax, bx), (ay, by) = grid.to_cell(np.array([a[0], b[0]]), np.array([a[1], b[1]]))
    cv2.line(cut, (int(ax), int(ay)), (int(bx), int(by)), 1, thickness=2)
    _, labels = cv2.connectedComponents(free & (1 - cut), connectivity=4)
    n = np.array([-u[1], u[0]])
    kernel = np.ones((3, 3), np.uint8)
    near_unknown = cv2.dilate(grid.unknown.astype(np.uint8), kernel) > 0
    near_blocked = cv2.dilate(((free == 0) & (cut == 0)).astype(np.uint8), kernel) > 0
    sides = []
    for sign in (1.0, -1.0):
        label = 0
        for d in np.arange(2 * res, s.probe + 3 * res, 0.5 * res):
            px, py = grid.to_cell(*(mid + sign * d * n))
            if grid.inside(px, py) and labels[int(py), int(px)] > 0:
                label = int(labels[int(py), int(px)])
                break
        if not label:
            return None
        region = labels == label
        cy, cx = np.nonzero(region)
        wx, wy = grid.to_world(cx, cy)
        depth = float(np.max(np.abs((wx - mid[0]) * n[0] + (wy - mid[1]) * n[1])))
        boundary = region & near_blocked
        open_fraction = float((boundary & near_unknown).sum()) / max(1, int(boundary.sum()))
        sides.append(_Side(-sign * n, region, len(cx) * res * res, depth, open_fraction))
    if np.array_equal(sides[0].region, sides[1].region):
        return None  # the two sides meet elsewhere: a gap in a wall, not a room's door
    return sides


def _room_side(grid: Grid, a, b, mid, u, s: DoorSettings):
    """(room mask, unit normal out of the room, area, how) or None when undecided.

    The room side is closed by walls and room-sized; the corridor side runs on into
    unmapped space or is bigger and deeper. Locally "robot deep in a room, a sliver of
    corridor seen through the door" and "corridor mapped, a sliver of room seen" look
    alike, so the sizes decide: a closed side too big for a room is the explored arena,
    and then the room is behind the door.
    """
    sides = _sides(grid, a, b, mid, u, s)
    if sides is None:
        return None

    def roomlike(side):
        return side.area <= s.room_max_area and side.depth <= s.room_max_depth

    closed = [side.open_fraction <= s.closed_fraction for side in sides]
    if closed[0] != closed[1]:
        shut, other = (sides[0], sides[1]) if closed[0] else (sides[1], sides[0])
        if roomlike(shut):
            if shut.area < s.room_min_area:
                return None  # a closed niche, not a room
            return shut.region, shut.out, shut.area, "closed"
        if other.depth <= s.room_max_depth:
            return other.region, other.out, other.area, "behind-explored"
        return None
    if closed[0]:
        small, big = sorted(sides, key=lambda side: side.area)
        if roomlike(small) and small.area >= s.room_min_area and big.area >= s.area_ratio * small.area:
            return small.region, small.out, small.area, "smaller"
        return None
    shallow, deep = sorted(sides, key=lambda side: side.depth)
    if shallow.depth <= s.room_max_depth and deep.depth >= shallow.depth + s.depth_margin:
        return shallow.region, shallow.out, shallow.area, "shallower"
    return None


def _corner(grid: Grid, a, b, room, out, s: DoorSettings, rays: int = 3) -> bool:
    """The line cuts off a corner: right behind it, on the room side, there is mostly wall.

    A doorway leads on: rays from across its line into the room run room_min_depth over
    floor, or reach unmapped space (a room not seen yet). On a SLAM map, lines across a
    room corner or across the gaps that LiDAR shadows leave in a wall face also pass the
    jamb and side tests; behind them most rays meet a wall within a few cells (one may
    slip through a shadow hole in that wall), or the floor behind them is a sliver along
    unmapped space, less than a room_min_depth square. A room seen through its door from
    the corridor shows more floor than that (SIM: 0.08 m^2 and up, slivers 0.04 at most).
    """
    if room.sum() * grid.resolution ** 2 < s.room_min_depth ** 2:
        return True
    step = 0.5 * grid.resolution
    blocked = 0
    for f in np.linspace(0.25, 0.75, rays):
        p = a + f * (b - a)
        for t in np.arange(step, s.room_min_depth, step):
            ix, iy = grid.to_cell(*(p - t * out))
            if not grid.inside(ix, iy) or grid.unknown[int(iy), int(ix)]:
                break
            if grid.occupied[int(iy), int(ix)]:
                blocked += 1
                break
    return blocked > rays // 2


def detect_doors(grid: Grid, s: DoorSettings, per_door: int = 16) -> list[Door]:
    """Doorways of the map, one per cluster of candidate lines.

    Of the lines across one doorway (the mouth, cross-sections just inside it, diagonals)
    the door line is the outermost: the one that leaves the most floor on the room side,
    i.e. that joins the two jambs' ends; among equally good ones the shortest. A door
    whose room lies inside another door's room (a step in an L-shaped room) is dropped:
    the outer door's look covers it, and its stop would stand in that room. A line with
    mostly wall or a sliver of floor right behind it is a cut-off corner (_corner).
    """
    res2 = grid.resolution ** 2
    doors = []
    for group in _clusters(_candidates(grid, s), s):
        best = None
        for a, b, mid, u, _, width in group[:per_door]:
            side = _room_side(grid, a, b, mid, u, s)
            if side is None:
                continue
            room, out, area, how = side
            if _corner(grid, a, b, room, out, s):
                continue
            rank = (round(area / (4 * res2)), -width)
            if best is None or rank > best[0]:
                best = (rank, Door(a, b, mid, out, width, room, area, how))
        if best is not None:
            doors.append(best[1])
    nested = [any(o is not d and o.room_area > d.room_area and not (d.room & ~o.room).any() for o in doors)
              for d in doors]
    return [d for d, inner in zip(doors, nested) if not inner]


def _in_room(grid: Grid, door: Door, xy, grow: int = 2) -> bool:
    ix, iy = grid.to_cell(*xy)
    if not grid.inside(ix, iy):
        return False
    x0, x1 = max(0, int(ix) - grow), min(grid.width, int(ix) + grow + 1)
    y0, y1 = max(0, int(iy) - grow), min(grid.height, int(iy) + grow + 1)
    return bool(door.room[y0:y1, x0:x1].any())


def room_done(grid: Grid, door: Door, signs=(), room_boxes=()) -> bool:
    """A confirmed sign hangs in this room (one sign per room), or a confirmed room box covers it."""
    for xy, facing in signs:
        if _in_room(grid, door, np.asarray(xy) + 0.1 * np.asarray(facing)):
            return True
    if len(room_boxes):
        cy, cx = np.nonzero(door.room)
        if len(cx):
            wx, wy = grid.to_world(cx, cy)
            for box in room_boxes:
                if box.contains(wx, wy).mean() > 0.5:
                    return True
    return False


def _view(grid: Grid, costmap: Grid, door: Door, reach, s: DoorSettings, sign=1.0):
    """First corridor-side stop on the door's normal the planner accepts.

    sign > 0: a look, facing the room, within view_max_cost of the walls. sign < 0: an
    exit, facing away from the room; any stop the planner accepts will do, and further
    out is tried as well (the corridor side may start with a narrow passage).
    """
    distances = s.view_distances if sign > 0 else (*s.view_distances, *(2 * d for d in s.view_distances))
    max_cost = s.view_max_cost if sign > 0 else 98
    for d in distances:
        x, y = door.mid + d * door.out
        ix, iy = costmap.to_cell(x, y)
        if not (costmap.inside(ix, iy) and reach[int(iy), int(ix)]):
            continue
        if costmap.value(x, y) > max_cost or not grid.is_free(x, y):
            continue
        if not line_of_sight(grid, (x, y), tuple(door.mid), stop_short=0.0):
            continue
        heading = -door.out if sign > 0 else door.out
        return float(x), float(y), math.atan2(heading[1], heading[0])
    if sign > 0:
        return None
    # an exit whose normal runs into unmapped space (the door line is slanted): the
    # reachable corridor-side cell nearest the first stop, facing away from the door
    target = door.mid + s.view_distances[0] * door.out
    ok = reach & (costmap.data <= max_cost) & ~door.room
    cy, cx = np.nonzero(ok)
    if not len(cx):
        return None
    wx, wy = costmap.to_world(cx, cy)
    away = (wx - door.mid[0]) * door.out[0] + (wy - door.mid[1]) * door.out[1] > 0.5 * s.view_distances[-1]
    free = grid.values(wx, wy)
    keep = away & (free >= 0) & (free <= grid.free_threshold)
    if not keep.any():
        return None
    wx, wy = wx[keep], wy[keep]
    k = int(np.argmin(np.hypot(wx - target[0], wy - target[1])))
    x, y = float(wx[k]), float(wy[k])
    return x, y, math.atan2(y - door.mid[1], x - door.mid[0])


def _gain(coverage, grid: Grid, door: Door, x, y, yaw, unseen) -> float:
    """Rays of the view that end on unseen walls of the room or in its unmapped space."""
    cs = coverage.settings
    half = 0.5 * cs.hfov_rad * cs.fov_fraction
    angles = yaw + np.arange(-half, half + 1e-9, math.radians(cs.ray_step_deg))
    wall, kind, dist, ix, iy = coverage._visible_wall_rays(grid, *camera_xy(x, y, yaw), angles)
    wall &= sign_fits(cs, angles - yaw, dist)  # as coverage.mark() counts it
    near_room = cv2.dilate(door.room.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ok = grid.inside(ix, iy)
    ixc, iyc = np.clip(ix, 0, grid.width - 1), np.clip(iy, 0, grid.height - 1)
    in_room = ok & near_room[iyc, ixc]
    gain = (wall & in_room & unseen[iyc, ixc]).sum()
    gain += cs.unknown_weight * ((kind == 2) & in_room).sum()
    return float(gain)


def _matches(door: Door, keys, s: DoorSettings) -> bool:
    return any(math.hypot(door.mid[0] - k[0], door.mid[1] - k[1]) <= s.match_radius for k in keys)


def looked_rooms(coverage, grid: Grid, costmap: Grid, robot_xy, s: DoorSettings, looked=()) -> np.ndarray:
    """Floor cells of the rooms whose door needs no further look, for the safety net.

    looked: midpoints of the doors looked through. A door whose own stop would show too
    little unseen wall counts as well (its room was seen from elsewhere, e.g. the start
    spin). A door given up because its stop could not be reached does not: the corridor
    may still offer another view into that room.
    """
    mask = np.zeros(grid.data.shape, dtype=bool)
    reach = reachable_mask(costmap, *robot_xy)
    unseen = coverage.unseen_faces(grid)
    for door in detect_doors(grid, s):
        if not _matches(door, looked, s):
            view = _view(grid, costmap, door, reach, s)
            if view is None or _gain(coverage, grid, door, *view, unseen) >= s.min_gain:
                continue
        mask |= door.room
    return mask


def room_unfinished(coverage, grid: Grid, costmap: Grid, robot_xy, s: DoorSettings, visited=(),
                    blacklist=(), signs=(), room_boxes=()) -> bool:
    """The safety net brought the robot into this room and a view worth stay_min_gain is left in it.

    Driving out now would mostly mean coming back in for the next heading. The safety net still
    chooses the next stop, here or elsewhere; slivers of wall (a lower gain) do not count.
    False for a robot that merely started in the room: the corridor and its doors come first.
    """
    for door in detect_doors(grid, s):
        if (_in_room(grid, door, robot_xy, grow=0)
                and any(_in_room(grid, door, v[:2], grow=0) for v in visited)):
            view = coverage.next_view(grid, costmap, robot_xy, blacklist, mode="all", signs=signs,
                                      room_boxes=room_boxes, visited=visited, within=door.room)
            return view is not None and view[3] >= s.stay_min_gain
    return False


@dataclass
class RoomTurn:
    x: float
    y: float
    cost: int                       # global costmap cost at the spot
    door: Door


def next_room_turn(grid: Grid, costmap: Grid, robot_xy, s: DoorSettings, turned=(), signs=(), room_boxes=(),
                   max_cost: int = 62) -> RoomTurn | None:
    """The nearest room still to be searched by turning round in it, and its roomiest spot.

    The roomiest spot is the reachable floor cell with the lowest costmap cost: next to a wall
    Nav2 refuses to turn. A room with no spot up to max_cost is left to the safety net.
    turned: midpoints of the doors of rooms already done; rooms with a confirmed sign are skipped.
    """
    reach = reachable_mask(costmap, *robot_xy)
    cy, cx = np.nonzero(reach)
    if not len(cx):
        return None
    wx, wy = costmap.to_world(cx, cy)
    gx, gy = grid.to_cell(wx, wy)
    on_map = grid.inside(gx, gy)
    cx, cy, wx, wy, gx, gy = (v[on_map] for v in (cx, cy, wx, wy, gx, gy))
    best = None
    for door in detect_doors(grid, s):
        if _matches(door, turned, s) or room_done(grid, door, signs, room_boxes):
            continue
        floor = np.flatnonzero(door.room[gy, gx])
        if not len(floor):
            continue
        cost = costmap.data[cy[floor], cx[floor]]
        k = int(np.argmin(cost))
        if cost[k] > max_cost:
            continue
        x, y = float(wx[floor[k]]), float(wy[floor[k]])
        distance = math.hypot(x - robot_xy[0], y - robot_xy[1])
        if best is None or distance < best[0]:
            best = (distance, RoomTurn(x, y, int(cost[k]), door))
    return None if best is None else best[1]


def turn_around(steps: int, turn, look, done, max_refused: int = 3):
    """Turn and look, steps times, until done(); (looks made, turns refused).

    turn(k) goes on to the k-th heading and tells whether it got there; a refused one is tried
    again, and after max_refused refusals in a row the robot gives up on this spot.
    """
    looks = refused = in_a_row = 0
    for _ in range(steps):
        if done():
            break
        if turn(looks + 1):
            looks, in_a_row = looks + 1, 0
            look()
        else:
            refused, in_a_row = refused + 1, in_a_row + 1
            if in_a_row >= max_refused:
                break
    return looks, refused


def next_door_look(coverage, grid: Grid, costmap: Grid, robot_xy, s: DoorSettings,
                   inspected=(), blacklist=(), signs=(), room_boxes=(), exited=()):
    """The best door to look through (gain per travel), else an exit from the robot's room.

    Returns a DoorLook (kind "door" or "exit") or None: then only the safety net is left.
    inspected: door midpoints already looked through or given up; exited: doors left by.
    """
    doors = detect_doors(grid, s)
    if not doors:
        return None
    reach = reachable_mask(costmap, *robot_xy)
    unseen = coverage.unseen_faces(grid)
    travel_weight = coverage.settings.travel_weight
    blacklist_radius = coverage.settings.blacklist_radius

    def allowed(pose):
        return all(math.hypot(pose[0] - bx, pose[1] - by) > blacklist_radius for bx, by in blacklist)

    best = None
    for door in doors:
        if _matches(door, inspected, s) or room_done(grid, door, signs, room_boxes):
            continue
        view = _view(grid, costmap, door, reach, s)
        if view is None or not allowed(view):
            continue
        gain = _gain(coverage, grid, door, *view, unseen)
        if gain < s.min_gain:
            continue
        travel = math.hypot(view[0] - robot_xy[0], view[1] - robot_xy[1])
        score = gain / (1.0 + travel_weight * travel)
        if best is None or score > best.score:
            best = DoorLook(*view, gain, score, door)
    if best is not None:
        return best
    # nothing to look into from here: if the robot is in a room, leave it by its door
    for door in sorted(doors, key=lambda d: d.room_area):
        if _matches(door, exited, s) or not _in_room(grid, door, robot_xy, grow=0):
            continue
        view = _view(grid, costmap, door, reach, s, sign=-1.0)
        if view is not None and allowed(view):
            return DoorLook(*view, 0.0, 0.0, door, kind="exit")
    return None
