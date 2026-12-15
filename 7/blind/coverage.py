"""Camera-aware next-best-view search (replaces LiDAR-only frontier exploration).

Why: LiDAR frontiers are "done" once the 360-degree LiDAR has seen every wall,
but a sign is only readable when the camera faces it from a short,
fairly frontal range. A room can be fully mapped while its sign was never in
the camera view, so frontier exploration may stop (or wander) without having
read every sign.

How: keep a set of wall-surface cells the *camera* has looked at (within the
reading range and incidence limit). A candidate stop (x, y, yaw) is scored by
how many not-yet-seen wall cells it would bring into the camera view, plus a
small bonus for rays that end in unknown space (the LiDAR frontier term),
divided by the travel cost.

Two tiers keep it fast but complete:

1. "outside": stops only in the main open area (the corridor). Signs face out
   through their doorway so they can be read from outside the room; looking
   into every room-like pocket from the corridor finds them in a few stops.
   Pocket walls (room back/side walls) are weighted higher than corridor walls.
2. "inside": stops anywhere reachable, including inside pockets, as a safety
   net for signs that cannot be seen from the corridor.

Pockets are free cells beyond the main corridor. Erode the floor to separate
narrow doorways, select the largest component, then dilate only that component.

The search ends when no reachable stop can see any unseen wall or unknown
space, so it cannot loop forever: the wall cells and the unmapped area are
finite and each visit removes some.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from grid import Grid, cast_rays, incidence_cos, reachable_mask


CAMERA_AHEAD_M = 0.075  # camera in front of base_link: mark() casts from the camera


def camera_xy(x, y, yaw):
    """Lens centre for a base_link pose with a forward-facing camera."""
    return x + CAMERA_AHEAD_M * math.cos(yaw), y + CAMERA_AHEAD_M * math.sin(yaw)


@dataclass
class CoverageSettings:
    """Standalone defaults follow the calibrated real-size arena."""
    hfov_rad: float = math.radians(34.78)
    fov_fraction: float = 0.72          # only count the central part of the image
    max_range: float = 2.8              # metres at which a sign is still readable
    min_range: float = 0.38
    max_incidence_deg: float = 45.0     # steeper views do not count as "seen"
    ray_step_deg: float = 1.5
    candidate_spacing: float = 0.15
    candidate_max_cost: int = 60        # keep stops away from walls (0..98 scale)
    unknown_weight: float = 0.42
    travel_weight: float = 0.9          # per metre
    min_gain: float = 3.0               # minimum weighted rays for the fallback search
    room_look_min_gain: float = 6.0     # a room still worth a look shows this many unseen rays
    room_min_area: float = 0.18         # m^2; smaller pockets are not rooms
    room_match_radius: float = 0.35     # m; same room across map updates (centroid distance)
    blacklist_radius: float = 0.18
    pocket_opening_radius: float = 0.35 # > half a doorway, < half the corridor width
    pocket_min_area: float = 0.06       # m^2; ignore slivers
    pocket_wall_weight: float = 3.5     # room walls count more than corridor walls
    # Calibrated lens edges (distortion included) and the sign's half side: see sign_fits().
    # 0 keeps the fixed fov_fraction window only.
    half_left_rad: float = 0.0
    half_right_rad: float = 0.0
    marker_half_m: float = 0.0


def sign_fits(s: CoverageSettings, bearing, dist) -> np.ndarray:
    """Would a sign at this bearing (+ left) and range from the lens lie wholly in the image?

    |bearing| <= lens edge - atan(half side / range). Marking a wall as seen and scoring a
    view both use this test: if only marking did, a stop close to a wall would be chosen
    for wall it can never mark as seen.
    """
    bearing, dist = np.broadcast_arrays(np.asarray(bearing, dtype=float), np.asarray(dist, dtype=float))
    if not (s.marker_half_m > 0 and s.half_left_rad > 0 and s.half_right_rad > 0):
        return np.ones(bearing.shape, dtype=bool)
    edge = np.where(bearing >= 0, s.half_left_rad, s.half_right_rad)
    return np.abs(bearing) <= edge - np.arctan(s.marker_half_m / np.maximum(dist, 1e-3))


class HeadingWindow:
    """Gain of every heading at one stop, from rays cast all round it (ray_step_deg apart)."""

    def __init__(self, s: CoverageSettings):
        self.settings = s
        self.step = math.radians(s.ray_step_deg)
        self.angles = np.arange(0.0, 2 * math.pi, self.step)
        n, size = len(self.angles), max(1, int(round(s.hfov_rad * s.fov_fraction / self.step)))
        self.centre = 0.5 * (size - 1) * self.step
        self.offsets = np.arange(size) * self.step - self.centre      # ray bearings from the heading
        self.rays = (np.arange(n)[:, None] + np.arange(size)) % n     # [heading, ray in its window]

    def counted(self, wall, dist) -> np.ndarray:
        """[heading, ray]: wall rays count where a sign would fit in the image, others always.

        Rays start at the base; the lens is CAMERA_AHEAD_M in front of it along the heading.
        """
        d = dist[self.rays]
        ahead, left = d * np.cos(self.offsets) - CAMERA_AHEAD_M, d * np.sin(self.offsets)
        return ~wall[self.rays] | sign_fits(self.settings, np.arctan2(left, ahead), np.hypot(ahead, left))

    def best(self, useful, counted, used=()):
        """(gain, yaw) of the heading that collects most of the per-ray values in useful.

        used: headings already taken here. Those within half a window of one are left out.
        """
        sums = (useful[self.rays] * counted).sum(axis=1)
        for taken in used:
            turn = self.angles + self.centre - taken
            sums[np.abs(np.arctan2(np.sin(turn), np.cos(turn))) < 0.5 * len(self.offsets) * self.step] = 0.0
        j = int(np.argmax(sums))
        yaw = self.angles[j] + self.centre
        return float(sums[j]), math.atan2(math.sin(yaw), math.cos(yaw))


def pocket_mask(grid: Grid, opening_radius: float, min_area: float) -> np.ndarray:
    """Room-like free space left outside the restored corridor."""
    return split_free(grid, opening_radius, min_area)[1]


def split_free(grid: Grid, opening_radius: float, min_area: float):
    """(corridor core, pockets) of the free space.

    Core cells are disk centres in the largest connected part of the eroded
    floor. Dilating that core once restores the corridor footprint. Remaining
    free regions above the area threshold are pockets. If no disk fits on a
    partial map, keep all known floor available to the inside search.
    """
    free = grid.free.astype(np.uint8)
    r = max(1, int(round(opening_radius / grid.resolution)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    # Select before dilation: growing every component can reconnect rooms
    # through doorways too narrow for the disk to pass.
    eroded = cv2.erode(free, disk)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=4)
    if count <= 1:
        return np.zeros(free.shape, dtype=bool), free.astype(bool)
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    core = labels == main
    main_region = cv2.dilate(core.astype(np.uint8), disk) > 0
    pockets = (free > 0) & ~main_region
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pockets.astype(np.uint8), connectivity=8)
    min_cells = min_area / grid.resolution ** 2
    small = np.zeros(count, dtype=bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_cells
    pockets[small[labels]] = False
    return core, pockets


def sign_rooms(grid: Grid, labels: np.ndarray, signs, t_min=0.1, t_max=1.0, step=0.05) -> set:
    """Labels of the pockets that hold a confirmed sign.

    A sign hangs on its room's back wall and faces into the room, so walking
    from the sign along its facing direction enters that room's pocket first.
    Recomputed from the sign on every map, so it does not drift with the map.
    """
    found = set()
    for xy, facing in signs:
        for t in np.arange(t_min, t_max + 1e-9, step):
            ix, iy = grid.to_cell(np.array([xy[0] + t * facing[0]]), np.array([xy[1] + t * facing[1]]))
            if 0 <= ix[0] < grid.width and 0 <= iy[0] < grid.height and labels[iy[0], ix[0]] > 0:
                found.add(int(labels[iy[0], ix[0]]))
                break
    return found


def room_box_mask(grid: Grid, boxes) -> np.ndarray:
    """Cells on the floor of the given rooms (room_geometry.RoomBox: anything with .contains(x, y))."""
    mask = np.zeros(grid.data.shape, dtype=bool)
    if not boxes:
        return mask
    wx, wy = grid.to_world(*np.meshgrid(np.arange(grid.width), np.arange(grid.height)))
    for box in boxes:
        mask |= box.contains(wx, wy)
    return mask


class CameraCoverage:
    """Wall cells already inspected by the camera, keyed in world coordinates.

    Keys survive SLAM map growth (origin/size changes) because they are
    world-anchored; each mark also covers the 8 neighbours to tolerate small
    map shifts.
    """

    def __init__(self, resolution: float, settings: CoverageSettings | None = None):
        self.resolution = resolution
        self.settings = settings or CoverageSettings()
        self.seen: set[tuple[int, int]] = set()

    def snapshot(self) -> "CameraCoverage":
        """Independent copy, so planning can run while frames keep marking."""
        copy = CameraCoverage(self.resolution, self.settings)
        copy.seen = set(self.seen)
        return copy

    def _key(self, x, y):
        return int(math.floor(x / self.resolution)), int(math.floor(y / self.resolution))

    def _visible_wall_rays(self, grid: Grid, x: float, y: float, angles):
        s = self.settings
        dist, kind, ix, iy, bx, by = cast_rays(grid, x, y, angles, s.max_range)
        frontal = incidence_cos(grid, bx, by, angles) >= math.cos(math.radians(s.max_incidence_deg))
        wall = (kind == 1) & frontal & (dist >= s.min_range)
        return wall, kind, dist, ix, iy

    def mark(self, grid: Grid, x: float, y: float, yaw: float) -> int:
        """Record what the camera at (x, y, yaw) is looking at. Returns new cells."""
        s = self.settings
        half = 0.5 * s.hfov_rad * s.fov_fraction
        angles = yaw + np.arange(-half, half + 1e-9, math.radians(1.0))
        wall, _, dist, ix, iy = self._visible_wall_rays(grid, x, y, angles)
        wall &= sign_fits(s, angles - yaw, dist)
        before = len(self.seen)
        wx, wy = grid.to_world(ix[wall], iy[wall])
        for px, py in zip(wx, wy):
            kx, ky = self._key(px, py)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    self.seen.add((kx + dx, ky + dy))
        return len(self.seen) - before

    def forget(self, grid: Grid, floor: np.ndarray) -> None:
        """Count the walls around these floor cells as unseen again."""
        cy, cx = np.nonzero(cv2.dilate(floor.astype(np.uint8), np.ones((5, 5), np.uint8)))
        self.seen.difference_update(self._key(x, y) for x, y in zip(*grid.to_world(cx, cy)))

    def unseen_faces(self, grid: Grid) -> np.ndarray:
        faces = grid.faces.copy()
        cy, cx = np.nonzero(faces)
        if len(cx):
            wx, wy = grid.to_world(cx, cy)
            kx = np.floor(wx / self.resolution).astype(np.int64)
            ky = np.floor(wy / self.resolution).astype(np.int64)
            seen = np.fromiter(((a, b) in self.seen for a, b in zip(kx, ky)), bool, len(kx))
            faces[cy[seen], cx[seen]] = False
        return faces

    def remaining(self, grid: Grid) -> int:
        """Unseen wall-face cells, for logging."""
        return int(self.unseen_faces(grid).sum())

    def candidates(self, grid: Grid, costmap: Grid, robot_xy, blacklist=(), rooms=None):
        """World (x, y) of possible stops: reachable, off the walls, candidate_spacing apart.

        rooms: floor mask of rooms to search from inside. One with no such stop (too narrow,
        or the few good cells fall between the samples) gets its roomiest passable cells:
        otherwise the whole room would be left out without a word.
        """
        s = self.settings
        reachable = reachable_mask(costmap, *robot_xy)
        k = max(1, int(round(s.candidate_spacing / costmap.resolution)))
        known = reachable & (costmap.data >= 0)
        mask = known & (costmap.data <= s.candidate_max_cost)
        safe = known & (costmap.data < 99)
        if not mask.any() and safe.any():
            # a cramped start (a bay narrower than the stop clearance): use its roomiest cells
            mask = safe & (costmap.data <= int(costmap.data[safe].min()) + 10)
        sub = np.zeros_like(mask)
        sub[::k, ::k] = True
        if not (mask & sub).any():
            sub[:] = True
        chosen = mask & sub
        if rooms is not None and rooms.any():
            # the room mask lies on the map's grid, the candidates on the costmap's
            ix, iy = grid.to_cell(*costmap.to_world(*np.meshgrid(np.arange(costmap.width), np.arange(costmap.height))))
            count, labels = cv2.connectedComponents(rooms.astype(np.uint8), connectivity=4)
            room_of = np.where(grid.inside(ix, iy), labels[np.clip(iy, 0, grid.height - 1),
                                                           np.clip(ix, 0, grid.width - 1)], 0)
            for k in range(1, count):
                floor = safe & (room_of == k)
                if floor.any() and not (chosen & floor).any():
                    chosen |= floor & (costmap.data <= int(costmap.data[floor].min()) + 10)
        cy, cx = np.nonzero(chosen)
        if not len(cx):
            return np.empty(0), np.empty(0)
        wx, wy = costmap.to_world(cx, cy)
        on_free = grid.values(wx, wy)
        keep = (on_free >= 0) & (on_free <= grid.free_threshold)
        for bx, by in blacklist:
            keep &= np.hypot(wx - bx, wy - by) > s.blacklist_radius
        return wx[keep], wy[keep]

    def next_view(self, grid: Grid, costmap: Grid, robot_xy, blacklist=(), mode="all", signs=(),
                  room_boxes=(), looked=None, visited=(), within=None):
        """Best (x, y, yaw, gain, score, tier) stop, or None when nothing is left to see.

        mode "rooms" (goal-oriented): stops in the corridor only, and only the
        unseen walls of room-like pockets count; unknown space and corridor
        walls never justify a stop on their own (no map-completion trips).
        tier is then "rooms".

        mode "all" (safety net): every unseen wall counts and unknown space adds
        a bonus; tier is "outside" while a corridor stop still sees something,
        then "inside" (stops anywhere reachable, including inside rooms). It
        returns None only when no stop sees min_gain of unseen wall or unknown
        space, so a map whose walls were all seen still grows at its edges.

        signs: (xy, facing) of confirmed signs. A room holds one sign, so the
        walls of a room whose sign is confirmed no longer count, and no stop is
        placed inside it.
        room_boxes: the measured floors of those rooms (room_geometry.RoomBox).
        The restored corridor can extend into a doorway. The room box also
        covers that part of a confirmed room on a partial map.
        looked: floor cells of rooms already looked into through their door
        (doors.looked_rooms). What is still unseen in them (side walls) cannot be
        read from the corridor, so it only counts for stops inside these rooms.
        visited: (x, y, yaw) of the stops already made. Only their own view is used up: the
        lens covers about 25 deg, so one spot in a small room may need several headings.
        within: floor cells of one room: only stops on it count, and only for its own walls.
        """
        s = self.settings
        unseen = self.unseen_faces(grid)
        # "all" goes on without unseen walls: unknown space beyond the map's edge still
        # earns a stop, otherwise a small first map with every wall seen ends the search
        if mode == "rooms" and not unseen.any():
            return None
        pockets = pocket_mask(grid, s.pocket_opening_radius, s.pocket_min_area)
        done = np.zeros(pockets.shape, dtype=bool)
        if signs:
            _, labels = cv2.connectedComponents(pockets.astype(np.uint8), connectivity=8)
            done = np.isin(labels, list(sign_rooms(grid, labels, signs)))
        if len(room_boxes):
            done |= room_box_mask(grid, room_boxes)
        if done.any():
            unseen = unseen & ~(cv2.dilate(done.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            if mode == "rooms" and not unseen.any():
                return None
        near_pocket = cv2.dilate(pockets.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if mode == "rooms":
            unseen = unseen & near_pocket
            if not unseen.any():
                return None
            weight = np.ones(unseen.shape)
        else:
            weight = np.where(near_pocket, s.pocket_wall_weight, 1.0)
        if looked is None:
            looked = np.zeros(pockets.shape, dtype=bool)
        not_looked = ~(cv2.dilate(looked.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if within is not None:
            looked = within
            near_room = cv2.dilate(within.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        wx, wy = self.candidates(grid, costmap, robot_xy, blacklist, looked)
        if not len(wx):
            return None
        gx, gy = grid.to_cell(wx, wy)
        cell = (np.clip(gy, 0, grid.height - 1), np.clip(gx, 0, grid.width - 1))
        keep = ~done[cell]  # nothing left to find inside a room whose sign is confirmed
        if within is not None:
            keep &= within[cell]
        wx, wy, in_pocket, in_looked = wx[keep], wy[keep], pockets[cell][keep], looked[cell][keep]

        window = HeadingWindow(s)
        angles, n = window.angles, len(window.angles)
        best = {"rooms": None, "outside": None, "inside": None}
        for x, y, inside, in_room in zip(wx, wy, in_pocket | in_looked, in_looked):
            if mode == "rooms" and inside:
                continue
            wall, kind, dist, ix, iy = self._visible_wall_rays(grid, x, y, angles)
            # rays start at the base, but mark() counts from the camera ahead of it: a wall
            # nearer than this is never marked seen, so it must not earn gain either
            wall &= dist >= s.min_range + CAMERA_AHEAD_M
            useful = np.zeros(n)
            hit = np.zeros(n, dtype=bool)
            hit[wall] = unseen[iy[wall], ix[wall]]
            useful[hit] = weight[iy[hit], ix[hit]]
            if mode != "rooms":  # the safety net may also extend the map
                useful += ((kind == 2) & (dist < s.max_range)) * s.unknown_weight
            if within is not None or not in_room:
                counts = near_room if within is not None else not_looked
                useful *= counts[np.clip(iy, 0, grid.height - 1), np.clip(ix, 0, grid.width - 1)]
            if not useful.any():
                continue
            used = [v[2] for v in visited if math.hypot(x - v[0], y - v[1]) <= s.blacklist_radius]
            gain, yaw = window.best(useful, window.counted(wall, dist), used)
            if gain < s.min_gain:
                continue
            travel = math.hypot(x - robot_xy[0], y - robot_xy[1])
            score = gain / (1.0 + s.travel_weight * travel)
            tiers = ("rooms",) if mode == "rooms" else (("inside",) if inside else ("outside", "inside"))
            for tier in tiers:
                if best[tier] is None or score > best[tier][4]:
                    best[tier] = (float(x), float(y), yaw, gain, score, tier)
        return best["rooms"] or best["outside"] or best["inside"]


@dataclass
class RoomLook:
    x: float
    y: float
    yaw: float
    gain: float
    score: float
    centroid: tuple          # room-like pocket centroid (its identity)
    area: float


def room_regions(grid: Grid, settings: CoverageSettings):
    """Label image of room-like pockets (0 = none), their (centroid, area), and the corridor core."""
    core, pockets = split_free(grid, settings.pocket_opening_radius, settings.pocket_min_area)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        pockets.astype(np.uint8), connectivity=8)
    rooms = {}
    min_cells = settings.room_min_area / grid.resolution ** 2
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] >= min_cells:
            cx, cy = grid.to_world(centroids[k][0] - 0.5, centroids[k][1] - 0.5)
            rooms[k] = ((float(cx), float(cy)), stats[k, cv2.CC_STAT_AREA] * grid.resolution ** 2)
        else:
            labels[labels == k] = 0
    return labels, rooms, core


def next_room_look(coverage: CameraCoverage, grid: Grid, costmap: Grid, robot_xy,
                   inspected=(), blacklist=(), signs=()):
    """Goal-oriented step: one look into a room not yet looked into.

    The room picked is the one with the highest score = gain / (1 + travel_weight
    * distance): its unseen walls visible from the stop, discounted by travel.

    Room-like pockets come from the live map. For each one that has not been
    inspected (by centroid), the best corridor stop and heading is the one that
    sees most of *that room's* unseen walls (normally just outside its doorway,
    looking in). Rooms already seen well enough (e.g. from the start spin) are
    skipped. Returns a RoomLook or None when every room has been looked into.

    signs: (xy, facing) of confirmed signs. A room holds one sign, so a room
    whose sign is confirmed is done and never looked into again.
    Stops stand in the corridor core (not inside any room): a sign faces out
    through its doorway, so it is read from outside, and side walls that are
    only visible from inside a room cannot pull the robot in.
    """
    s = coverage.settings
    labels, rooms, core = room_regions(grid, s)
    done = sign_rooms(grid, labels, signs)
    todo = {k: v for k, v in rooms.items() if k not in done
            and all(math.hypot(v[0][0] - c[0], v[0][1] - c[1]) > s.room_match_radius for c in inspected)}
    if not todo:
        return None
    # each wall cell belongs to the room it borders (label dilated onto the walls)
    wall_room = cv2.dilate(labels.astype(np.uint16), np.ones((5, 5), np.uint8))
    unseen = coverage.unseen_faces(grid)
    wx, wy = coverage.candidates(grid, costmap, robot_xy, blacklist)
    if not len(wx):
        return None
    gx, gy = grid.to_cell(wx, wy)
    outside = core[np.clip(gy, 0, grid.height - 1), np.clip(gx, 0, grid.width - 1)]
    wx, wy = wx[outside], wy[outside]

    window = HeadingWindow(s)
    angles, n = window.angles, len(window.angles)
    best = {}
    for x, y in zip(wx, wy):
        wall, _, dist, ix, iy = coverage._visible_wall_rays(grid, x, y, angles)
        wall &= dist >= s.min_range + CAMERA_AHEAD_M
        room_of_ray = np.zeros(n, dtype=np.int64)
        useful = wall.copy()
        useful[wall] = unseen[iy[wall], ix[wall]]
        room_of_ray[useful] = wall_room[iy[useful], ix[useful]]
        travel = math.hypot(x - robot_xy[0], y - robot_xy[1])
        counted = window.counted(wall, dist)
        for k in set(room_of_ray[useful].tolist()) & todo.keys():
            gain, yaw = window.best((room_of_ray == k).astype(float), counted)
            score = gain / (1.0 + s.travel_weight * travel)
            if k not in best or score > best[k].score:
                best[k] = RoomLook(float(x), float(y), yaw, gain, score, todo[k][0], todo[k][1])
    # rooms with too little left to see count as inspected already
    worth = [look for look in best.values() if look.gain >= s.room_look_min_gain]
    if not worth:
        return None
    # best trade-off between new wall seen and travel: score = gain / (1 + travel_weight * d)
    return max(worth, key=lambda look: look.score)
