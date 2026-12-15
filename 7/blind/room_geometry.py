"""Entrance view pose and parking pose from a marker estimate and the LiDAR map.

The sign hangs on a room's back wall and faces out through the doorway. Walking
from the marker along its facing direction ``n`` (the "room axis"):

    back wall | marker -> room interior -> door (jambs end) -> corridor

At each step t we measure how far the free space reaches to the left and right
(rays on the SLAM map, i.e. accumulated LiDAR). Inside the room both sides are
bounded by walls; once the axis leaves the room at least one side opens up into
the corridor. That first opening is the door line ``t_door``.

* view pose  = outside the door on the axis, facing the marker  (question 1)
* park pose  = inside the room between door and back wall       (question 2)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from grid import Grid, cast_rays, line_of_sight


@dataclass
class RoomProfile:
    marker: np.ndarray        # marker position (x, y)
    facing: np.ndarray        # unit vector from the wall into the room
    t: np.ndarray             # distances along the axis
    left: np.ndarray          # free extent to the left at each t
    right: np.ndarray         # free extent to the right at each t
    t_end: float              # last free t along the axis
    t_door: float | None      # door line (None if not found)
    method: str               # how t_door was found

    @property
    def perp(self) -> np.ndarray:
        return np.array([-self.facing[1], self.facing[0]])

    def point(self, t: float, lateral: float = 0.0) -> np.ndarray:
        return self.marker + t * self.facing + lateral * self.perp

    def extents_at(self, t: float):
        i = int(np.argmin(np.abs(self.t - t)))
        return float(self.left[i]), float(self.right[i])


@dataclass
class RoomBox:
    """The floor of a room: from the marker's wall to the door line, side wall to side wall."""
    marker: np.ndarray
    facing: np.ndarray        # unit vector from the wall into the room
    depth: float              # door line, metres from the marker
    left: float               # free extent to the left of the axis inside the room
    right: float

    def contains(self, x, y) -> np.ndarray:
        """True for points on the room floor (arrays or scalars)."""
        dx, dy = np.asarray(x) - self.marker[0], np.asarray(y) - self.marker[1]
        t = dx * self.facing[0] + dy * self.facing[1]
        lateral = -dx * self.facing[1] + dy * self.facing[0]   # + is left
        return (t >= 0.0) & (t <= self.depth) & (lateral <= self.left) & (lateral >= -self.right)


def room_box(profile: RoomProfile) -> RoomBox | None:
    """The room in front of a sign, measured by its profile; None without a door line.

    The side extents are the median over the room's depth: the room is a rectangle,
    and the median ignores a short gap in a side wall that would let one ray run far.
    """
    if profile.t_door is None:
        return None
    inside = profile.t < profile.t_door
    if not inside.any():
        return None
    return RoomBox(profile.marker.copy(), profile.facing.copy(), float(profile.t_door),
                   float(np.median(profile.left[inside])), float(np.median(profile.right[inside])))


def room_profile(grid: Grid, marker, facing, *, t_start: float = 0.10,
                 t_max: float = 4.0, step: float = 0.05, side_cap: float = 2.0,
                 sustain: float = 0.10, near_wall_t: float = 0.30, width_jump: float = 0.40,
                 back_window=(0.2, 0.7)) -> RoomProfile:
    """Free extent left and right along the sign's axis, and the door line.

    near_wall_t: closer to the sign than this is still its wall (no door line there).
    The door line is the first t where one side reaches side_cap for ``sustain`` m;
    failing that, where the free width exceeds the width measured in ``back_window``
    by ``width_jump``.
    """
    marker = np.asarray(marker, dtype=float)
    facing = np.asarray(facing, dtype=float)
    facing = facing / np.linalg.norm(facing)
    perp = np.array([-facing[1], facing[0]])
    left_angle = math.atan2(perp[1], perp[0])
    right_angle = left_angle + math.pi

    ts, lefts, rights = [], [], []
    for t in np.arange(t_start, t_max + 1e-9, step):
        c = marker + t * facing
        v = grid.value(*c)
        if v < 0 or v >= grid.occupied_threshold:
            if t < near_wall_t:  # still hugging the wall the marker hangs on
                continue
            break
        dist, kind, *_ = cast_rays(grid, c[0], c[1], [left_angle, right_angle], side_cap)
        # only a run through known free space up to side_cap is an opening; unknown
        # space (a room interior not mapped yet) bounds the side, so a half-mapped
        # room cannot fake an early door line
        lefts.append(side_cap if kind[0] == 0 else dist[0])
        rights.append(side_cap if kind[1] == 0 else dist[1])
        ts.append(t)

    t_arr, left, right = np.array(ts), np.array(lefts), np.array(rights)
    t_end = float(t_arr[-1]) if len(t_arr) else 0.0
    profile = RoomProfile(marker, facing, t_arr, left, right, t_end, None, "none")
    if len(t_arr) < 3:
        return profile

    need = max(1, int(round(sustain / step)) + 1)
    opened = np.maximum(left, right) >= side_cap - 1e-6
    for i in range(len(t_arr) - need + 1):
        if t_arr[i] > near_wall_t and opened[i:i + need].all():
            profile.t_door, profile.method = float(t_arr[i]), "side_opens"
            return profile

    # fallback: the free width jumps well beyond the width near the back wall
    width = left + right
    near_back = (t_arr >= back_window[0]) & (t_arr <= back_window[1])
    if near_back.any():
        reference = float(np.median(width[near_back]))
        jumped = width > reference + width_jump
        for i in range(len(t_arr) - need + 1):
            if t_arr[i] > back_window[1] and jumped[i:i + need].all():
                profile.t_door, profile.method = float(t_arr[i]), "width_jump"
                return profile
    return profile


def rooms_left_to_right(signs) -> list:
    """Keys of ``signs`` (key -> (sign xy, facing unit vector)) ordered left to right as
    seen by someone standing in front of the signs and looking at them.

    Depends only on the signs, not on the start pose or heading.
    """
    facing = sum(np.asarray(n, float) for _, n in signs.values())
    look = -facing / (np.linalg.norm(facing) or 1.0)
    left = np.array([-look[1], look[0]])
    return sorted(signs, key=lambda k: float(np.dot(np.asarray(signs[k][0], float), left)), reverse=True)


def _lateral_offsets(max_lateral, step):
    """0, +step, -step, +2 step, ... up to max_lateral (nearest the axis first)."""
    out = [0.0]
    k = 1
    while k * step <= max_lateral + 1e-9:
        out += [round(k * step, 6), -round(k * step, 6)]
        k += 1
    return out


def _pose_facing(point, target):
    return (float(point[0]), float(point[1]),
            math.atan2(target[1] - point[1], target[0] - point[0]))


def view_pose(grid: Grid, costmap: Grid, profile: RoomProfile, *,
              outside_margin: float = 0.45, min_outside: float = 0.30,
              max_outside: float = 1.0, min_distance: float = 0.8,
              max_distance: float = 2.8, max_view_angle_deg: float = 20.0,
              max_cost: int = 45, fallback_distance: float = 2.0, exclude=None,
              max_lateral: float = 0.30, lateral_step: float = 0.10):
    """Entrance stop: on the room axis just outside the door, facing the sign.

    Returns ``(x, y, yaw)`` or None. ``exclude`` lists (x, y) points to avoid
    (views that already failed). Offsets from the axis go up to ``max_lateral``.
    """
    m = profile.marker
    if profile.t_door is not None:
        lo, hi = profile.t_door + min_outside, profile.t_door + max_outside
        preferred = profile.t_door + outside_margin
    else:  # no door found: stand at a sensible reading distance
        lo, hi = min_distance, max_distance
        preferred = fallback_distance
    lo, hi = max(lo, min_distance), min(hi, max_distance)
    best = None
    for d in np.arange(lo, hi + 1e-9, 0.05):
        for e in _lateral_offsets(max_lateral, lateral_step):
            if math.hypot(d, e) > max_distance + 1e-9:
                continue
            if math.degrees(math.atan2(abs(e), d)) > max_view_angle_deg:
                continue
            p = profile.point(d, e)
            if exclude and any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.25 for q in exclude):
                continue
            if not grid.is_free(*p):
                continue
            cost = costmap.value(*p)
            if cost < 0 or cost > max_cost:
                continue
            if not line_of_sight(grid, p, m):
                continue
            score = abs(d - preferred) + 1.5 * abs(e) + cost / 200.0
            if best is None or score < best[0]:
                best = (score, p)
    return None if best is None else _pose_facing(best[1], m)


def park_pose(grid: Grid, costmap: Grid, profile: RoomProfile, view=None, *,
              back_clearance: float = 0.45, door_clearance: float = 0.30,
              side_clearance: float = 0.30, min_from_view: float = 0.30,
              fallback_from_wall: float = 0.8, max_lateral: float = 0.40):
    """Parking stop inside the room on (or near) its axis, facing the sign.

    LiDAR/map method: between ``back_clearance`` from the back wall and
    ``door_clearance`` inside the door line, centred enough to keep
    ``side_clearance`` from both side walls, lowest Nav2 cost preferred.
    Vision-only fallback (no door found): ``fallback_from_wall`` from the marker.
    """
    m, facing = profile.marker, profile.facing
    yaw = math.atan2(-facing[1], -facing[0])  # same heading as when driving in
    if profile.t_door is not None:
        lo, hi = back_clearance, profile.t_door - door_clearance
        if hi < lo:
            lo = hi = max(0.3, 0.5 * profile.t_door)
        preferred = min(max(0.5 * profile.t_door, lo), hi)
        method = "lidar_map"
    else:
        lo = hi = preferred = fallback_from_wall
        method = "vision_fallback"

    best = None
    for t in np.arange(lo, hi + 1e-9, 0.05):
        left, right = profile.extents_at(t)
        for e in np.arange(-max_lateral, max_lateral + 1e-3, 0.05):
            # stay at least side_clearance from both side walls at this depth
            if left - e < side_clearance or right + e < side_clearance:
                continue
            p = profile.point(t, e)
            if not grid.is_free(*p):
                continue
            cost = costmap.value(*p)
            if cost < 0 or cost >= 99:
                continue
            if view is not None and math.hypot(p[0] - view[0], p[1] - view[1]) < min_from_view:
                continue
            score = abs(t - preferred) + 1.0 * abs(e) + 0.5 * cost / 100.0
            if best is None or score < best[0]:
                best = (score, p)
    if best is None:
        return None, method
    return (float(best[1][0]), float(best[1][1]), yaw), method
