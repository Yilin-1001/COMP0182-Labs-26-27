"""Offline checks for the blind-search geometry on the shipped SIM map (no ROS).

Run from the lab folder:  python3 blind/tests/test_offline.py
"""

import json
import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LAB / "blind"), str(LAB / "scripts")]

from coverage import CameraCoverage, CoverageSettings, next_room_look  # noqa: E402
from grid import Grid, inflate, line_of_sight, wall_facing  # noqa: E402
from room_geometry import park_pose, room_profile, rooms_left_to_right, view_pose  # noqa: E402
import spawn  # noqa: E402
from sim_assets import arena_pose_to_world, load_task  # noqa: E402


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class SimArena:
    grid = Grid.from_map_yaml(LAB / "maps/arena.yaml")
    costmap = inflate(grid)
    geometry = json.loads((LAB / "config/static/arena.json").read_text())
    task = load_task(LAB / "config/static/sim_task.yaml")

    @classmethod
    def world(cls, pose):
        return arena_pose_to_world(cls.geometry, pose)

    @classmethod
    def markers(cls):
        """station -> (marker id, marker xy, facing unit vector) in the map frame."""
        out = {}
        for station, spec in cls.task["markers"]["placements"].items():
            x, y, yaw = cls.world([*spec["position_arena_m"][:2], spec["facing_yaw_arena_rad"]])
            out[station] = (spec["id"], np.array([x, y]), np.array([math.cos(yaw), math.sin(yaw)]))
        return out


class GeometryTests(unittest.TestCase):
    def test_wall_normal_matches_true_facing(self):
        for station, (_, m, n) in SimArena.markers().items():
            est = wall_facing(SimArena.grid, *m, toward=m + n)
            self.assertIsNotNone(est, station)
            err = math.degrees(math.acos(np.clip(np.dot(est, n), -1, 1)))
            self.assertLess(err, 5.0, station)

    def test_view_and_park_poses_match_the_course_stations(self):
        for station, (_, m, n) in SimArena.markers().items():
            profile = room_profile(SimArena.grid, m, n)
            self.assertIsNotNone(profile.t_door, station)
            # door line is where the dividers end: 5.58 - 3.90 = 1.68 m from the marker
            self.assertAlmostEqual(profile.t_door, 1.68, delta=0.12, msg=station)

            view = view_pose(SimArena.grid, SimArena.costmap, profile)
            park, method = park_pose(SimArena.grid, SimArena.costmap, profile, view)
            self.assertIsNotNone(view, station)
            self.assertIsNotNone(park, station)
            self.assertEqual(method, "lidar_map")

            station_spec = SimArena.task["stations"][station]
            ref_view = SimArena.world(station_spec["observation_pose_arena"])
            ref_park = SimArena.world(station_spec["entry_pose_arena"])
            print(f"\n{station}: t_door={profile.t_door:.2f} ({profile.method})"
                  f"\n  view {np.round(view, 2)} vs course {np.round(ref_view, 2)}"
                  f"\n  park {np.round(park, 2)} vs course {np.round(ref_park, 2)}")
            self.assertLess(math.hypot(view[0] - ref_view[0], view[1] - ref_view[1]), 0.25)
            self.assertLess(abs(wrap(view[2] - ref_view[2])), 0.15)
            self.assertLess(math.hypot(park[0] - ref_park[0], park[1] - ref_park[1]), 0.35)
            self.assertLess(abs(wrap(park[2] - ref_park[2])), 0.15)
            # park is inside the room, at least 0.3 m from the view stop
            self.assertGreaterEqual(math.hypot(park[0] - view[0], park[1] - view[1]), 0.3)
            t_park = float(np.dot(np.array(park[:2]) - m, n))
            self.assertLess(t_park, profile.t_door - 0.25)


class SpawnTests(unittest.TestCase):
    """START=random / hidden for `make sim` (scripts/spawn.py)."""

    def test_same_seed_same_pose(self):
        g, t = SimArena.geometry, SimArena.task
        for mode in ("random", "hidden"):
            self.assertEqual(spawn.resolve_start(mode, 7, g, t)[0], spawn.resolve_start(mode, 7, g, t)[0])
        self.assertEqual(spawn.resolve_start("A", "", g, t)[0], list(t["start"]["pose_arena"]))
        self.assertEqual(spawn.resolve_start("1.0,1.0,0.5", "", g, t)[0], [1.0, 1.0, 0.5])
        with self.assertRaises(ValueError):
            spawn.resolve_start("0.1,0.1,0", "", g, t)  # inside the perimeter wall

    def test_spawns_are_free_outside_the_rooms_and_hidden_sees_no_sign(self):
        g, t = SimArena.geometry, SimArena.task
        # start A looks straight into the middle room: that is what made it easy
        self.assertTrue(spawn.visible_signs(g, t, *t["start"]["pose_arena"][:2]))
        for mode in ("random", "hidden"):
            for seed in range(200):
                x, y, _ = spawn.resolve_start(mode, seed, g, t)[0]
                self.assertGreaterEqual(spawn.clearance(g, x, y) + 1e-9, spawn.CLEARANCE_M)
                self.assertLess(y, spawn.room_line_y(g))
                # free on the shipped map, ~0.4 m from the rasterised walls (inscribed: 99 at 0.15 m)
                self.assertLessEqual(SimArena.costmap.value(*SimArena.world([x, y, 0.0])[:2]), 50, (mode, seed))
                if mode == "hidden":
                    self.assertEqual(spawn.visible_signs(g, t, x, y), [], (seed, x, y))
                    for _, m, _ in SimArena.markers().values():
                        self.assertFalse(line_of_sight(SimArena.grid, SimArena.world([x, y, 0])[:2], m),
                                         (seed, x, y))

    def test_room_names_do_not_depend_on_the_frame(self):
        stations = {s: (m, n) for s, (_, m, n) in SimArena.markers().items()}
        for angle in np.linspace(-math.pi, math.pi, 13):
            c, s = math.cos(angle), math.sin(angle)
            R = np.array([[c, -s], [s, c]])
            rotated = {k: (R @ m + np.array([0.7, -1.3]), R @ n) for k, (m, n) in stations.items()}
            self.assertEqual(rooms_left_to_right(rotated), ["B1", "B2", "B3"], angle)


def simulated_detection(grid, pose, marker, facing, *, hfov=math.pi / 3,
                        max_range=3.0, max_view_deg=60.0):
    """A generous stand-in for the camera: in view, in range, unobstructed, frontal enough."""
    x, y, yaw = pose
    d = marker - np.array([x, y])
    dist = float(np.linalg.norm(d))
    bearing = wrap(math.atan2(d[1], d[0]) - yaw)
    view = math.degrees(math.acos(np.clip(np.dot(-d / dist, facing), -1, 1)))
    return (dist <= max_range and abs(bearing) <= 0.5 * hfov - math.radians(5)
            and view <= max_view_deg and line_of_sight(grid, (x, y), marker))


class SearchTests(unittest.TestCase):
    """Simulated runs of the exploration phase (perfect localisation, simple camera).

    goal_oriented=True is the current design: look into rooms from the corridor,
    and as soon as a sign is sighted go to its entrance and confirm it there.
    goal_oriented=False is the earlier full camera-coverage search, for comparison.
    """

    def run_search(self, start, goal_oriented=True, max_stops=30):
        grid, costmap = SimArena.grid, SimArena.costmap
        markers = {mid: (station, m, n) for station, (mid, m, n) in SimArena.markers().items()}
        coverage = CameraCoverage(grid.resolution, CoverageSettings())
        sighted, confirmed, stops = set(), {}, []
        state = {"pose": tuple(start), "travelled": 0.0, "room_looks": []}

        def look(pose):
            coverage.mark(grid, *pose)
            new = False
            for mid, (_, m, n) in markers.items():
                if mid not in sighted and simulated_detection(grid, pose, m, n):
                    sighted.add(mid)
                    new = True
            return new

        def sweep(x, y, yaw0, yaw1, interrupt):
            turn = wrap(yaw1 - yaw0)
            for k in range(1, int(abs(turn) / math.radians(15)) + 1):
                yaw = yaw0 + math.copysign(k * math.radians(15), turn)
                if look((x, y, yaw)) and interrupt:
                    return (x, y, yaw)
            look((x, y, yaw1))
            return None

        def drive(goal, interrupt):
            # Nav2 RPP with rotate-to-heading: turn to the path, drive, turn to the goal yaw.
            # The camera keeps looking; a new sighting cancels the goal (interrupt).
            x0, y0, yaw0 = state["pose"]
            x1, y1, yaw1 = goal
            length = math.hypot(x1 - x0, y1 - y0)
            stop = None
            if length > 0.05:
                heading = math.atan2(y1 - y0, x1 - x0)
                stop = sweep(x0, y0, yaw0, heading, interrupt)
                for d in np.arange(0.2, length, 0.2):
                    if stop:
                        break
                    pose = (x0 + d * math.cos(heading), y0 + d * math.sin(heading), heading)
                    if look(pose) and interrupt:
                        stop = pose
                yaw0 = heading
            stop = stop or sweep(x1, y1, yaw0, yaw1, interrupt) or (x1, y1, yaw1)
            state["travelled"] += math.hypot(stop[0] - x0, stop[1] - y0)
            state["pose"] = stop
            return stop

        for k in range(12):  # start: a full spin
            look((start[0], start[1], start[2] + k * math.pi / 6))
        failed, inspected = set(), []
        while len(confirmed) < len(markers) and len(stops) < max_stops:
            pending = [mid for mid in sighted if mid not in confirmed and mid not in failed]
            if goal_oriented and pending:
                mid = min(pending, key=lambda i: np.linalg.norm(markers[i][1] - state["pose"][:2]))
                _, m, n = markers[mid]
                view = view_pose(grid, costmap, room_profile(grid, m, n))
                stops.append(("confirm", markers[mid][0]))
                pose = drive(view, interrupt=False)
                if view is not None and simulated_detection(grid, pose, m, n):
                    confirmed[mid] = pose
                else:
                    failed.add(mid)
                continue
            if not goal_oriented:
                confirmed.update({mid: None for mid in sighted})
                if len(confirmed) == len(markers):
                    break
            # a confirmed sign closes its room (the live node passes the same list)
            signs = [markers[mid][1:] for mid in confirmed] if goal_oriented else []
            if goal_oriented:
                room = next_room_look(coverage, grid, costmap, state["pose"][:2], inspected, signs=signs)
                if room is not None:
                    inspected.append(room.centroid)
                    stops.append(("room", round(room.gain)))
                    state["room_looks"].append((room.x, room.y))
                    drive((room.x, room.y, room.yaw), interrupt=True)
                    continue
            nxt = coverage.next_view(grid, costmap, state["pose"][:2], mode="all", signs=signs)
            if nxt is None:
                break
            stops.append((nxt[5], round(nxt[3])))
            drive(nxt[:3], interrupt=goal_oriented)
        if not goal_oriented and len(confirmed) == len(markers):
            # the earlier design then toured every entrance (Room 1 -> 2 -> 3) to read the signs
            for mid in sorted(markers, key=lambda i: markers[i][0]):
                _, m, n = markers[mid]
                view = view_pose(grid, costmap, room_profile(grid, m, n))
                stops.append(("tour", markers[mid][0]))
                drive(view, interrupt=False)
        self.room_looks = state["room_looks"]
        return confirmed, stops, state["travelled"]

    def starts(self):
        a = SimArena.task["start"]["pose_arena"]
        return [a, [1.0, 1.0, 0.0], [5.4, 1.0, math.pi], [a[0], 1.2, -math.pi / 2], [5.4, 3.2, math.pi]]

    def test_goal_oriented_search_confirms_every_entrance(self):
        for start_arena in self.starts():
            confirmed, stops, travelled = self.run_search(SimArena.world(start_arena))
            explore = sum(1 for s in stops if s[0] != "confirm")
            print(f"\nstart {np.round(start_arena, 2)}: {explore} explore + "
                  f"{len(stops) - explore} confirm stops, {travelled:.1f} m\n  {stops}")
            self.assertEqual(len(confirmed), 3, start_arena)
            # each confirmed entrance pose reads its own sign
            for mid, pose in confirmed.items():
                station, m, n = {i: (s, mm, nn) for s, (i, mm, nn) in SimArena.markers().items()}[mid]
                self.assertTrue(simulated_detection(SimArena.grid, pose, m, n), station)

    def test_search_from_hidden_spawns(self):
        """make sim START=hidden: every sign is out of sight at the start, still all 3 confirmed."""
        for seed in range(8):
            start_arena = spawn.resolve_start("hidden", seed, SimArena.geometry, SimArena.task)[0]
            confirmed, stops, travelled = self.run_search(SimArena.world(start_arena))
            explore = sum(1 for s in stops if s[0] != "confirm")
            print(f"\nhidden seed {seed} start {np.round(start_arena, 2)}: {explore} explore + "
                  f"{len(stops) - explore} confirm stops, {travelled:.1f} m\n  {stops}")
            self.assertEqual(len(confirmed), 3, (seed, start_arena))

    def test_room_looks_stay_outside_the_fruit_rooms(self):
        """A room-look stop never stands inside a fruit room (behind its door line)."""
        rooms = list(SimArena.markers().values())
        for start_arena in self.starts():
            self.run_search(SimArena.world(start_arena))
            for xy in self.room_looks:
                for mid, m, n in rooms:
                    d = np.asarray(xy) - m
                    depth, lateral = float(d @ n), float(d @ np.array([-n[1], n[0]]))
                    # door line 1.68 m from the sign; the corridor core reaches ~0.3 m past it
                    inside = 0.0 < depth < 1.68 - 0.35 and abs(lateral) < 0.6
                    self.assertFalse(inside, f"room look at {np.round(xy, 2)} is inside room of id {mid}")

    def test_goal_oriented_is_shorter_than_full_coverage(self):
        totals = {True: [0, 0.0], False: [0, 0.0]}
        for start_arena in self.starts():
            for goal_oriented in (True, False):
                confirmed, stops, travelled = self.run_search(SimArena.world(start_arena), goal_oriented)
                totals[goal_oriented][0] += len(stops)
                totals[goal_oriented][1] += travelled
        print(f"\ngoal-oriented: {totals[True][0]} stops, {totals[True][1]:.1f} m in total; "
              f"full coverage: {totals[False][0]} stops, {totals[False][1]:.1f} m "
              f"(including its entrance tour)")
        self.assertLessEqual(totals[True][1], totals[False][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
