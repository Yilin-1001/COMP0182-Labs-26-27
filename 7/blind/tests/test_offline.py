"""Offline checks for the blind-search geometry on the shipped SIM map (no ROS).

Run from the lab folder:  python3 blind/tests/test_offline.py
ARENA=real picks the real-size map with blind/config_real.yaml and config/nav_tuning_real.yaml;
BLIND_CONFIG=FILE tests another settings file.
"""

import json
import math
import os
from pathlib import Path
import sys
import time
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LAB / "blind"), str(LAB / "scripts")]

from arenas import arena_files, arena_name  # noqa: E402
from escape import choose_twist, footprint_clearance  # noqa: E402
from coverage import (CAMERA_AHEAD_M, CameraCoverage, CoverageSettings, HeadingWindow, camera_xy,  # noqa: E402
                      next_room_look, sign_fits, split_free)
from doors import detect_doors, looked_rooms, next_door_look, next_room_turn, room_unfinished, turn_around, _in_room  # noqa: E402
from grid import Grid, escape_target, inflate, line_of_sight, on_wall, passable, reachable_mask, wall_facing  # noqa: E402
from room_geometry import park_pose, room_box, room_profile, rooms_left_to_right, view_pose  # noqa: E402
import settings  # noqa: E402
import spawn  # noqa: E402
from sim_assets import CAMERA_XYZ, add_markers, arena_pose_to_world, load_task  # noqa: E402
from vision import (MarkerObservation, MarkerTrack, default_intrinsics, glimpse_geometry, make_detector,  # noqa: E402
                    matrix_quaternion, observe, observe_pose, quaternion_matrix)

ARENA = arena_name(os.environ.get("ARENA", ""))
FILES = arena_files(ARENA)
CONFIG_FILE = settings.config_path(ARENA, os.environ.get("BLIND_CONFIG", ""))
CFG = settings.for_robot(settings.load(CONFIG_FILE), "tb_test", sim=True)
TUNING = settings.load(settings.nav_tuning_path(ARENA))


def nav_cost(distance: float) -> int:
    """grid.inflate's 0..98 cost at this distance from a wall, for the arena's Nav2 tuning."""
    k = settings.costmap_kwargs(TUNING)
    if distance > k["radius"]:
        return 0
    raw = int(252.0 * math.exp(-k["scaling"] * (distance - k["inscribed"])))
    return 1 + (97 * (raw - 1)) // 251


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class MarkerScaleTests(unittest.TestCase):
    def test_spawned_marker_matches_pnp_scale(self):
        for arena, expected in (("practice", 0.18), ("real", 0.14)):
            files = arena_files(arena)
            task = load_task(files["task"])
            cfg = settings.load(settings.config_path(arena))
            ids, side, _ = settings.marker_task(cfg, arena, sim=True)
            xml = add_markers(files["world"].read_text(), json.loads(files["geometry"].read_text()),
                              task, LAB / "models")
            world = ET.fromstring(xml).find("world")
            for station, placement in task["markers"]["placements"].items():
                with self.subTest(arena=arena, station=station):
                    include = world.find(f"include[name='lab7_marker_{station}']")
                    folder = LAB / "models" / include.findtext("uri").removeprefix("model://")
                    model = ET.parse(folder / "model.sdf")
                    board = list(map(float, model.findtext(".//plane/size").split()))
                    self.assertEqual(board, [task["markers"]["board_size_m"]] * 2)
                    material = next((folder / "materials/scripts").glob("*.material")).read_text()
                    self.assertIn("material " + model.findtext(".//script/name"), material)
                    texture, = [line.split()[1] for line in material.splitlines()
                                if line.strip().startswith("texture ")]
                    img = cv2.imread(str(folder / "materials/textures" / texture), cv2.IMREAD_GRAYSCALE)
                    _, detected = make_detector(task["marker_dictionary"])(img)
                    self.assertEqual(detected.flatten().tolist(), [placement["id"]])
                    self.assertIn(placement["id"], ids)
                    _, _, w, h = cv2.boundingRect((img < 128).astype(np.uint8))
                    self.assertAlmostEqual(side, expected)
                    self.assertAlmostEqual(board[0] * w / img.shape[1], side)
                    self.assertAlmostEqual(board[1] * h / img.shape[0], side)


class SimArena:
    grid = Grid.from_map_yaml(FILES["map"])
    costmap = inflate(grid, **settings.costmap_kwargs(TUNING))
    geometry = json.loads(FILES["geometry"].read_text())
    task = load_task(FILES["task"])
    coverage = settings.coverage_settings(CFG, settings.marker_task(CFG, ARENA, sim=True)[1])
    doors = settings.door_settings(CFG)
    room_look = settings.room_look_method(CFG)
    scale = 1.0 if ARENA == "practice" else 0.5   # tolerances shrink with the arena

    @classmethod
    def profile(cls, grid, m, n):
        return room_profile(grid, m, n, **settings.profile_kwargs(CFG))

    @classmethod
    def view(cls, grid, costmap, profile):
        kwargs = settings.view_kwargs(CFG)
        if profile.t_door is not None:
            kwargs.update(settings.door_kwargs(CFG))
        return view_pose(grid, costmap, profile, **kwargs)

    @classmethod
    def door(cls, station):
        """True door line of a station: metres from its sign to the end of the room dividers."""
        return cls.task["markers"]["placements"][station]["position_arena_m"][1] - spawn.room_line_y(cls.geometry)

    @classmethod
    def half_width(cls, station):
        """Lateral distance from a sign to its room's nearer side wall (true geometry)."""
        x, y, _ = cls.task["markers"]["placements"][station]["position_arena_m"]
        mid = y - cls.door(station) / 2
        gaps = [x0 - x if x0 > x else x - x1 for x0, y0, x1, y1 in (w["bounds_m"] for w in cls.geometry["walls"])
                if y0 <= mid <= y1 and not (x0 <= x <= x1)]
        return min(gaps)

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
            est = wall_facing(SimArena.grid, *m, toward=m + n,
                              radius=CFG["vision"].get("wall_facing_radius", 0.25))
            self.assertIsNotNone(est, station)
            err = math.degrees(math.acos(np.clip(np.dot(est, n), -1, 1)))
            self.assertLess(err, 5.0, station)

    def test_park_prefers_the_lidar_return_on_the_sign_wall(self):
        """Real run: the camera put the sign 0.58 m short of its wall (LiDAR 1.47 m, camera 0.89 m).
        The LiDAR return lies on the mapped wall and the camera position on open floor."""
        radius = CFG["park"]["on_wall_m"]
        for station, (_, m, n) in SimArena.markers().items():
            short = m + 0.58 * SimArena.scale * 2 * n   # 0.58 m on the real-size arena
            self.assertTrue(on_wall(SimArena.grid, *m, radius), station)
            self.assertTrue(SimArena.grid.is_free(*short), station)
            self.assertFalse(on_wall(SimArena.grid, *short, radius), station)

    def test_view_and_park_poses_match_the_course_stations(self):
        for station, (_, m, n) in SimArena.markers().items():
            profile = SimArena.profile(SimArena.grid, m, n)
            self.assertIsNotNone(profile.t_door, station)
            # door line is where the dividers end (practice: 5.58 - 3.90 = 1.68 m from the marker)
            self.assertAlmostEqual(profile.t_door, SimArena.door(station), delta=0.12, msg=station)

            view = SimArena.view(SimArena.grid, SimArena.costmap, profile)
            park, method = park_pose(SimArena.grid, SimArena.costmap, profile, view, **settings.park_kwargs(CFG))
            self.assertIsNotNone(view, station)
            self.assertIsNotNone(park, station)
            self.assertEqual(method, "lidar_map")

            station_spec = SimArena.task["stations"][station]
            ref_view = SimArena.world(station_spec["observation_pose_arena"])
            ref_park = SimArena.world(station_spec["entry_pose_arena"])
            print(f"\n{station}: t_door={profile.t_door:.2f} ({profile.method})"
                  f"\n  view {np.round(view, 2)} vs course {np.round(ref_view, 2)}"
                  f"\n  park {np.round(park, 2)} vs course {np.round(ref_park, 2)}")
            k = SimArena.scale
            self.assertLess(math.hypot(view[0] - ref_view[0], view[1] - ref_view[1]), 0.25 * k)
            self.assertLess(abs(wrap(view[2] - ref_view[2])), 0.15)
            self.assertLess(math.hypot(park[0] - ref_park[0], park[1] - ref_park[1]), 0.35 * k)
            self.assertLess(abs(wrap(park[2] - ref_park[2])), 0.15)
            # park is inside the room, at least park_min_from_view from the view stop
            self.assertGreaterEqual(math.hypot(park[0] - view[0], park[1] - view[1]),
                                    CFG["room"]["park_min_from_view"] - 1e-9)
            t_park = float(np.dot(np.array(park[:2]) - m, n))
            self.assertLess(t_park, profile.t_door - 0.25 * k)


class CoverageTests(unittest.TestCase):
    def test_reading_limits_and_camera_mount(self):
        mount = settings.load(LAB / "config/camera_mount_real.yaml")
        self.assertEqual(tuple(mount["xyz_m"]), CAMERA_XYZ)
        self.assertEqual(mount["rpy_deg"], [0, 0, 0])
        self.assertEqual(CAMERA_AHEAD_M, CAMERA_XYZ[0])
        s, room, vision = SimArena.coverage, CFG["room"], CFG["vision"]
        tolerance = CFG["mission"]["heading_tolerance_rad"]
        self.assertLess(tolerance, 0.5 * s.hfov_rad * s.fov_fraction)
        self.assertGreaterEqual(tolerance, TUNING["goal_heading_tolerance_rad"])
        for stage in ("sighted", "estimate"):
            self.assertEqual(vision[stage + "_max_distance"], s.max_range)
            self.assertEqual(vision[stage + "_max_view_deg"], s.max_incidence_deg)
        # a stop planned at the near limit may end goal tolerance nearer and must still read
        self.assertLess(vision["min_distance"], s.min_range)
        self.assertGreaterEqual(room["view_min_distance"], s.min_range + CAMERA_AHEAD_M)
        self.assertLessEqual(room["view_min_distance"], room["fallback_view_distance"])
        self.assertLessEqual(room["fallback_view_distance"], room["view_max_distance"])
        self.assertLessEqual(room["view_max_distance"], s.max_range)
        self.assertLessEqual(room["max_view_angle_deg"], s.max_incidence_deg)
        for station in SimArena.markers():
            for offset in SimArena.doors.view_distances:
                distance = SimArena.door(station) + offset - CAMERA_AHEAD_M
                self.assertTrue(s.min_range <= distance <= s.max_range)

    def test_no_coverage_while_nav2_turns(self):
        """Frames taken while turning are blurred on REAL: the limit must lie below the turn rate."""
        for arena in ("practice", "real"):
            camera = settings.load(settings.CONFIGS[arena])["camera"]
            turn = settings.load(settings.NAV_TUNING[arena])["max_turn_rate_radps"]
            self.assertLess(camera["coverage_max_turn_radps"], 0.5 * turn)

    def test_sign_fits_agrees_with_the_projected_corners(self):
        """sign_fits against the calibrated lens itself: all four corners inside the image."""
        s, cal = SimArena.coverage, CFG["camera"]["calibration"]
        K, D = np.asarray(cal["K"]), np.asarray(cal["D"])
        h = s.marker_half_m
        corners = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])
        limits = {}
        for distance in (0.45, 0.6, 0.8, 1.0, 2.0, 2.8):
            for side in (1, -1):  # + is left of the image
                inside = []
                for deg in np.arange(0.0, 20.0, 0.1):
                    b = side * math.radians(deg)
                    centre = np.array([-distance * math.sin(b), 0.0, distance * math.cos(b)])
                    px = cv2.projectPoints(corners, np.array([0.0, -b, 0.0]), centre, K, D)[0][:, 0, 0]
                    if px.min() < 0 or px.max() > cal["width"] - 1:
                        break
                    inside.append(deg)
                model = [d for d in np.arange(0.0, 20.0, 0.1) if sign_fits(s, side * math.radians(d), distance)]
                limits[distance, side] = max(inside)
                self.assertAlmostEqual(max(model), max(inside), delta=0.5, msg=f"{distance} m, side {side}")
        self.assertLess(limits[0.45, -1], 0.5 * math.degrees(s.hfov_rad) * s.fov_fraction)

    def test_planned_views_are_marked_as_seen(self):
        """The wall a close stop is chosen for is the wall marked from it (no endless returns)."""
        s = SimArena.coverage
        for wall_at in (0.5, 0.7, 1.0):
            data = np.zeros((160, 160), dtype=np.int16)
            data[:, 80 + round(wall_at / 0.02)] = 100
            grid = Grid(data, 0.02, -1.6, -1.6)
            coverage, window = CameraCoverage(grid.resolution, s), HeadingWindow(s)
            def rays():
                wall, _, dist, ix, iy = coverage._visible_wall_rays(grid, 0.0, 0.0, window.angles)
                wall &= dist >= s.min_range + CAMERA_AHEAD_M
                useful = np.zeros(len(wall))
                useful[wall] = coverage.unseen_faces(grid)[iy[wall], ix[wall]]
                return useful, window.counted(wall, dist)
            useful, counted = rays()
            gain, yaw = window.best(useful, counted)
            j = int(np.argmin(np.abs(np.angle(np.exp(1j * (window.angles + window.centre - yaw))))))
            self.assertGreater(gain, 0)
            coverage.mark(grid, *camera_xy(0.0, 0.0, yaw), yaw)
            useful, counted = rays()
            self.assertLessEqual((useful[window.rays] * counted).sum(axis=1)[j], 1, f"wall at {wall_at} m")

    def test_revisit_candidates_respect_camera_limits(self):
        s = SimArena.coverage
        radii, angles = settings.revisit_samples(CFG["coverage"])
        self.assertTrue(radii)
        self.assertTrue(all(s.min_range + CAMERA_AHEAD_M <= d <= s.max_range for d in radii))
        self.assertEqual(angles[0], 0)
        self.assertEqual(max(map(abs, angles)), s.max_incidence_deg)
        self.assertEqual(set(angles), {-a for a in angles})
        radii, angles = settings.revisit_samples(dict(CFG["coverage"], min_range=1.5,
                                                     max_range=1.7, max_incidence_deg=23))
        self.assertEqual(radii, [1.5 + CAMERA_AHEAD_M])
        self.assertEqual(max(map(abs, angles)), 23)

    def test_lens_distance_bearing_and_incidence(self):
        grid = Grid(np.zeros((200, 200), dtype=np.int16), 0.05, -5, -5)
        s = SimArena.coverage
        def visible(distance, bearing=0.0, incidence=0.0):
            marker = np.array([CAMERA_AHEAD_M + distance * math.cos(bearing), distance * math.sin(bearing)])
            facing = -np.array([math.cos(bearing + incidence), math.sin(bearing + incidence)])
            return simulated_detection(grid, (0, 0, 0), marker, facing)
        self.assertFalse(visible(s.min_range - 0.01))
        self.assertTrue(visible(s.min_range + 0.01))
        self.assertTrue(visible(s.max_range - 0.01))
        self.assertFalse(visible(s.max_range + 0.01))
        half = s.hfov_rad * s.fov_fraction / 2
        self.assertTrue(visible(1.0, half - 0.01))
        self.assertFalse(visible(1.0, half + 0.01))
        self.assertTrue(visible(1.0, incidence=math.radians(s.max_incidence_deg)))
        self.assertFalse(visible(1.0, incidence=math.radians(s.max_incidence_deg + 1)))

    def test_oblique_readings_give_a_rough_place_to_look(self):
        """Gazebo, 15 December: a sign decoded 58 times at 62 deg incidence was dropped for good."""
        grid = SimArena.grid
        for station, (mid, m, n) in SimArena.markers().items():
            side = np.array([-n[1], n[0]])
            camera = m + 0.25 * n + 0.45 * side * (1 if station != "B2" else 0.4)
            bad_facing = n * 0.6 + side * 0.8      # an oblique PnP normal, off by 53 deg
            seen = [MarkerObservation(i, m + 0.01 * side * (i % 3), bad_facing, camera, 0.5, 62.0, 0.0, True)
                    for i in range(5)]
            xy, facing = glimpse_geometry(seen, grid, CFG["vision"].get("wall_facing_radius", 0.25))
            self.assertLess(np.linalg.norm(xy - m), 0.05, station)
            self.assertGreater(float(facing @ n), math.cos(math.radians(10)), station)
            self.assertIsNone(glimpse_geometry(seen[:2], grid))

    def test_track_rejects_out_of_range_observations_even_without_alternatives(self):
        s = SimArena.coverage
        track = MarkerTrack(1, None, min_distance=s.min_range, max_distance=s.max_range,
                            max_view_deg=s.max_incidence_deg)
        for distance, angle in [(s.min_range - .01, 0), (s.max_range + .01, 0),
                                (1, s.max_incidence_deg + 1)]:
            track.add(MarkerObservation(1, np.ones(2), np.ones(2), np.zeros(2), distance, angle, 0, True))
        self.assertIsNone(track.estimate())
        track.add(MarkerObservation(2, np.ones(2), np.ones(2), np.zeros(2), 1, 0, 0, False))
        self.assertEqual(track.estimate()[3], 1)
        self.assertIsNone(track.estimate(still_only=True))

    def test_nbv_sampling_and_gain_thresholds(self):
        s = SimArena.coverage
        self.assertEqual(s.ray_step_deg, CFG["coverage"].get("ray_step_deg", CoverageSettings.ray_step_deg))
        self.assertAlmostEqual(360 / s.ray_step_deg, round(360 / s.ray_step_deg))
        rays = round(math.degrees(s.hfov_rad) * s.fov_fraction / s.ray_step_deg)
        self.assertGreaterEqual(rays, s.room_look_min_gain)
        self.assertGreaterEqual(rays * s.unknown_weight, max(s.min_gain, SimArena.doors.min_gain))
        self.assertLess(s.min_range, s.max_range)

    def test_room_interiors_are_pockets_and_observation_poses_are_outside(self):
        """A narrow door must not merge even a wide room into the corridor."""
        grid, s = SimArena.grid, SimArena.coverage
        core, pockets = split_free(grid, s.pocket_opening_radius, s.pocket_min_area)
        self.assertFalse((core & pockets).any())
        for station, poses in SimArena.task["stations"].items():
            with self.subTest(station=station):
                ix, iy = grid.to_cell(*SimArena.world(poses["entry_pose_arena"])[:2])
                self.assertTrue(pockets[iy, ix])
                ix, iy = grid.to_cell(*SimArena.world(poses["observation_pose_arena"])[:2])
                self.assertFalse(pockets[iy, ix])

    def test_partial_map_without_a_corridor_keeps_known_floor_searchable(self):
        data = np.full((20, 20), -1, dtype=np.int16)
        data[3:17, 6:14] = 0  # 0.40 m wide, too narrow for the 0.60 m disk
        grid = Grid(data, 0.05, 0.0, 0.0)
        core, pockets = split_free(grid, opening_radius=0.30, min_area=0.05)
        self.assertFalse(core.any())
        np.testing.assert_array_equal(pockets, grid.free)

    def test_safety_net_uses_pockets_when_outside_stops_are_exhausted(self):
        grid, costmap, s = SimArena.grid, SimArena.costmap, SimArena.coverage
        coverage = CameraCoverage(grid.resolution, s)
        start = SimArena.world(SimArena.task["start"]["pose_arena"])[:2]
        _, pockets = split_free(grid, s.pocket_opening_radius, s.pocket_min_area)
        wx, wy = coverage.candidates(grid, costmap, start)
        ix, iy = grid.to_cell(wx, wy)
        outside = ~pockets[iy, ix]
        blocked = list(zip(wx[outside], wy[outside]))
        for blacklist, tier in (([], "outside"), (blocked, "inside")):
            with self.subTest(tier=tier):
                stop = coverage.next_view(grid, costmap, start, blacklist=blacklist)
                self.assertIsNotNone(stop)
                self.assertEqual(stop[5], tier)
                ix, iy = grid.to_cell(*stop[:2])
                self.assertEqual(pockets[iy, ix], tier == "inside")

    def test_rooms_looked_into_earn_no_more_corridor_stops(self):
        """After the door look only a stop inside the room can show the rest of its walls."""
        grid, costmap = SimArena.grid, SimArena.costmap
        start = SimArena.world(SimArena.task["start"]["pose_arena"])[:2]
        coverage = CameraCoverage(grid.resolution, SimArena.coverage)
        cy, cx = np.nonzero(grid.faces)
        coverage.seen.update(coverage._key(x, y) for x, y in zip(*grid.to_world(cx, cy)))
        doors = detect_doors(grid, SimArena.doors)
        for door in doors:
            coverage.forget(grid, door.room)
        self.assertGreater(coverage.remaining(grid), 0)
        self.assertEqual(coverage.next_view(grid, costmap, start)[5], "outside")
        rooms = [looked_rooms(coverage, grid, costmap, start, SimArena.doors, keys)
                 for keys in ((), [doors[0].key], [d.key for d in doors])]
        self.assertFalse(rooms[0][doors[0].room].any())  # not looked into: the corridor still counts
        self.assertTrue(rooms[1][doors[0].room].all())
        stop = coverage.next_view(grid, costmap, start, looked=rooms[2])
        self.assertIsNotNone(stop)
        self.assertEqual(stop[5], "inside")
        ix, iy = grid.to_cell(*stop[:2])
        self.assertTrue(rooms[2][iy, ix])

    def test_no_exit_from_a_room_with_views_left(self):
        """A room the safety net entered is left once its useful views are made, not after the first."""
        grid, costmap = SimArena.grid, SimArena.costmap
        for door in detect_doors(grid, SimArena.doors):
            iy, ix = np.nonzero(door.room & (costmap.data < 99))
            best = np.argmin(costmap.data[iy, ix])
            x, y = map(float, grid.to_world(ix[best], iy[best]))
            coverage = CameraCoverage(grid.resolution, SimArena.coverage)
            args = (coverage, grid, costmap)
            # a robot that started here, or whose safety-net stops lie elsewhere, leaves by the door
            self.assertFalse(room_unfinished(*args, (x, y), SimArena.doors))
            outside = (*(door.mid + 0.3 * door.out), 0.0)
            self.assertFalse(room_unfinished(*args, (x, y), SimArena.doors, [outside]))
            visited = [(x, y, 0.0)]
            coverage.mark(grid, *camera_xy(x, y, 0.0), 0.0)
            while room_unfinished(*args, visited[-1][:2], SimArena.doors, visited):
                view = coverage.next_view(*args[1:], visited[-1][:2], visited=visited, within=door.room)
                self.assertTrue(_in_room(grid, door, view[:2], grow=1), (np.round(door.mid, 2), np.round(view[:2], 2)))
                coverage.mark(grid, *camera_xy(*view[:3]), view[2])
                visited.append(view[:3])
                self.assertLess(len(visited), 20, np.round(door.mid, 2))
            self.assertGreater(len(visited), 1, np.round(door.mid, 2))

    def test_a_used_stop_stays_open_for_other_headings(self):
        """In a closed 0.6 m box every wall is near one spot: one heading used, the others remain."""
        s = SimArena.coverage
        size = round(2 * (s.min_range + CAMERA_AHEAD_M + 0.1) / 0.05)
        data = np.full((size + 2, size + 2), 100, dtype=np.int16)
        data[1:-1, 1:-1] = 0
        grid = Grid(data, 0.05, 0.0, 0.0)
        costmap = Grid(np.where(data == 100, 100, 99).astype(np.int16), 0.05, 0.0, 0.0)
        mid = (size + 2) // 2
        costmap.data[mid, mid] = 0                # the only place to stand
        here = tuple(float(v) for v in grid.to_world(mid, mid))
        coverage, visited = CameraCoverage(grid.resolution, s), []
        while (stop := coverage.next_view(grid, costmap, here, visited=visited)) is not None:
            for x, y, yaw in visited:             # nothing is marked: only `visited` uses views up
                self.assertGreaterEqual(abs(wrap(stop[2] - yaw)), math.radians(10))
            visited.append(stop[:3])
            self.assertLess(len(visited), 40)
        self.assertGreaterEqual(len(visited), 4)  # all four walls

    def test_a_narrow_room_still_gets_a_stop(self):
        """Gazebo, 15 December: no cell of a reachable room was under candidate_max_cost at the
        sampled positions, so the safety net never entered it and missed the sign inside."""
        grid, costmap = SimArena.grid, SimArena.costmap
        start = SimArena.world(SimArena.task["start"]["pose_arena"])[:2]
        coverage = CameraCoverage(grid.resolution, SimArena.coverage)
        for door in detect_doors(grid, SimArena.doors):
            room = door.room
            tight = Grid(np.where(room & (costmap.data < 99), np.maximum(costmap.data, 80), costmap.data),
                         costmap.resolution, costmap.origin_x, costmap.origin_y)
            if not (room & reachable_mask(tight, *start) & (tight.data < 99)).any():
                continue
            def inside(**kw):
                ix, iy = grid.to_cell(*coverage.candidates(grid, tight, start, **kw))
                return int(room[iy, ix].sum())
            self.assertEqual(inside(), 0)
            self.assertGreater(inside(rooms=room), 0, np.round(door.mid, 2))

    def test_safety_net_heads_for_unmapped_space_once_every_wall_is_seen(self):
        """A 2 x 2.5 m area whose walls the camera has all seen, with a gap to unmapped space:
        the safety net still has somewhere to go (the gap), instead of ending the search."""
        data = np.full((60, 80), -1, dtype=np.int16)    # 4 x 3 m, unknown
        data[4:57, 4:47] = 100                           # walls ...
        data[5:56, 5:46] = 0                             # ... around a free area
        data[25:36, 46:51] = 0                           # gap in the right wall, then unknown
        grid = Grid(data, 0.05, 0.0, 0.0)
        coverage = CameraCoverage(grid.resolution, CoverageSettings())  # a synthetic map: defaults
        cy, cx = np.nonzero(grid.faces)
        for wx, wy in zip(*grid.to_world(cx, cy)):
            coverage.seen.add(coverage._key(wx, wy))
        self.assertEqual(coverage.remaining(grid), 0)
        stop = coverage.next_view(grid, inflate(grid), (1.25, 1.5), mode="all")
        self.assertIsNotNone(stop)
        self.assertEqual(stop[5], "outside")


class DetectorTests(unittest.TestCase):
    """A sign at the frame edge has no white quiet zone (seen on the real robot)."""

    @staticmethod
    def marker(marker_id, side):
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
        return cv2.cvtColor(draw(d, marker_id, side), cv2.COLOR_GRAY2BGR)

    def test_marker_touching_the_bottom_edge_is_found(self):
        image = np.full((480, 640, 3), 200, np.uint8)
        image[360:480, 300:420] = self.marker(42, 120)
        self.assertIsNone(make_detector("DICT_4X4_50", pad_px=0)(image)[1])
        corners, ids = make_detector("DICT_4X4_50")(image)
        self.assertEqual(ids.ravel().tolist(), [42])
        np.testing.assert_allclose(corners[0].reshape(4, 2).min(axis=0), [300, 360], atol=1.0)

    def test_corners_are_in_the_original_pixels(self):
        image = np.full((480, 640, 3), 255, np.uint8)
        image[100:220, 300:420] = self.marker(7, 120)
        corners, ids = make_detector("DICT_4X4_50")(image)
        self.assertEqual(ids.ravel().tolist(), [7])
        np.testing.assert_allclose(corners[0].reshape(4, 2),
                                   [[300, 100], [419, 100], [419, 219], [300, 219]], atol=1.0)


class DecoderInterfaceTests(unittest.TestCase):
    """camera_decoder -> blind_search: marker poses relative to the camera instead of images."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(LAB / "packages/camera_decoder"))
        try:
            from camera_decoder import FeatureExtractor
        except ImportError as error:  # PyAV missing: the course decoder cannot load
            raise unittest.SkipTest(f"camera_decoder unavailable: {error}")
        cls.side = 0.1
        cls.extractor = FeatureExtractor(cls.side, "DICT_4X4_50", math.radians(60.0), ids={7, 23, 42})
        image = np.full((480, 640, 3), 255, np.uint8)
        image[150:270, 250:370] = DetectorTests.marker(42, 120)
        image[300:360, 60:120] = DetectorTests.marker(9, 60)   # not one of the course's signs
        cls.image = image

    def test_a_frame_gives_only_the_course_signs_with_their_pose(self):
        found = self.extractor.markers(cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY))
        self.assertEqual([m[0] for m in found], [42])
        _, R, t = found[0]
        # 120 px of a 0.1 m square under a 60 deg, 640 px wide pinhole: about 0.46 m away, ahead
        f = 320 / math.tan(math.radians(30))
        self.assertAlmostEqual(float(t[2]), 0.1 * 120 / 120 * f / 120, delta=0.03)
        self.assertGreater(float(-R[:, 2] @ (t / np.linalg.norm(t))), 0.95)  # the sign faces the camera

    def test_real_camera_calibration_is_scoped_and_shared(self):
        from camera_decoder import FeatureExtractor
        cfg = settings.load(settings.config_path("real"))
        real = settings.for_robot(cfg, "tb_111", False)
        self.assertAlmostEqual(math.degrees(settings.coverage_settings(real).hfov_rad), 34.78, places=2)
        self.assertAlmostEqual(real["mission"]["start_spin_step_deg"], 360 / 15)
        self.assertEqual(cfg["mission"]["start_spin_step_deg"], 45)
        for arena in ("practice", "real"):
            sim = settings.for_robot(settings.load(settings.config_path(arena)), "tb_test", True)
            self.assertEqual(sim["camera"]["calibration"], real["camera"]["calibration"])
            self.assertEqual(sim["camera"]["hfov_deg"], real["camera"]["hfov_deg"])
            step = sim["mission"]["start_spin_step_deg"]
            self.assertLessEqual(step, sim["camera"]["hfov_deg"] * sim["coverage"]["fov_fraction"])
            if arena == "real":
                self.assertEqual(settings.coverage_settings(sim), settings.coverage_settings(real))
                self.assertEqual(settings.door_settings(sim), settings.door_settings(real))
        other = settings.for_robot(cfg, "tb_116", False)["camera"]
        self.assertNotIn("calibration", other)
        self.assertEqual(other["hfov_deg"], 60.0)

        extractor = FeatureExtractor(self.side, "DICT_4X4_50", math.radians(60),
                                     calibration=real["camera"]["calibration"])
        extractor.set_camera_info([1.0] * 9, [])
        extractor.markers(np.zeros((480, 720), np.uint8))
        np.testing.assert_allclose(extractor.camera_matrix,
                                   [[1149.52, 0, 370.57], [0, 1151.13, 259.11], [0, 0, 1]], atol=.005)
        np.testing.assert_allclose(extractor.dist_coeffs,
                                   [.139004, .226691, -.001694, .006378, -.777731], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "does not match"):
            extractor.markers(np.zeros((480, 640), np.uint8))

    def test_empty_frame_is_still_a_frame(self):
        self.assertEqual(self.extractor.markers(np.full((480, 640), 255, np.uint8)), [])

    def test_map_observation_matches_the_image_path(self):
        """Pose -> quaternion -> pose and the map observation equal those made from the image."""
        _, R, t = self.extractor.markers(cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY))[0]
        q = matrix_quaternion(R)
        R_map_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # optical frame of a camera facing +x
        t_map_cam = np.array([1.0, 2.0, 0.16])
        via_features = observe_pose(quaternion_matrix(*q), t, R_map_cam, t_map_cam, 5, True)
        corners, ids = make_detector("DICT_4X4_50")(self.image)
        K, D = default_intrinsics(640, 480, math.radians(60.0))
        via_image = observe(corners[ids.ravel().tolist().index(42)], self.side, K, D, R_map_cam, t_map_cam, 5, True)
        np.testing.assert_allclose(via_features.xy, via_image.xy, atol=1e-6)
        np.testing.assert_allclose(via_features.facing, via_image.facing, atol=1e-6)
        self.assertAlmostEqual(via_features.distance, via_image.distance, places=6)
        self.assertLess(via_features.xy[0], 2.0)  # in front of the camera, which faces +x from x = 1
        self.assertGreater(via_features.xy[0], 1.0)


class EscapeTargetTests(unittest.TestCase):
    """grid.escape_target: where to go so the A* accepts the start again (seen on tb_116)."""

    @staticmethod
    def room_map():
        """3 x 3 m, a 0.5 m wide, 0.6 m deep room open to the south, its back wall at y = 2.4."""
        res = 0.05
        data = np.zeros((60, 60), np.int16)
        data[0, :] = data[-1, :] = data[:, 0] = data[:, -1] = 100
        cell = lambda v: int(round(v / res))  # noqa: E731
        data[cell(1.8):cell(2.45), cell(1.2):cell(1.25)] = 100   # west wall of the room
        data[cell(1.8):cell(2.45), cell(1.75):cell(1.8)] = 100   # east wall
        data[cell(2.4):cell(2.45), cell(1.2):cell(1.8)] = 100    # back wall
        data[cell(0.5):cell(0.65), cell(2.5):cell(2.65)] = 100   # a block: its corner pocket
        return Grid(data, res, 0.0, 0.0)

    def test_stuck_against_the_back_wall_of_a_room(self):
        costmap = inflate(self.room_map(), **settings.costmap_kwargs(TUNING))
        x, y = 1.40, 2.30  # nose on the back wall, 0.1 m off the room's centre line
        self.assertGreaterEqual(costmap.value(x, y), 99)  # what the planner refused
        tx, ty = escape_target(costmap, x, y)
        self.assertLess(costmap.value(tx, ty), 99)
        self.assertTrue(1.25 < tx < 1.75 and ty < 2.4, (tx, ty))  # still in the room, not through a wall
        self.assertLess(math.hypot(tx - x, ty - y), 0.25)
        ix, iy = costmap.to_cell(tx, ty)
        self.assertTrue(passable(costmap)[int(iy) - 1:int(iy) + 2, int(ix) - 1:int(ix) + 2].all())

    def test_ignores_a_small_pocket(self):
        costmap = inflate(self.room_map(), **settings.costmap_kwargs(TUNING))
        data = costmap.data.copy()
        data[30:34, 30:34] = 99
        data[31:33, 31:33] = 0  # a 2 x 2 passable island
        island = Grid(data, costmap.resolution, 0.0, 0.0, occupied_threshold=99, free_threshold=98)
        tx, ty = escape_target(island, 1.6, 1.6)
        self.assertFalse(1.5 <= tx <= 1.7 and 1.5 <= ty <= 1.7, (tx, ty))

    def test_nothing_in_reach(self):
        costmap = inflate(self.room_map(), **settings.costmap_kwargs(TUNING))
        self.assertIsNone(escape_target(costmap, 1.5, 2.3, max_radius=0.05))


class EscapeMotionTests(unittest.TestCase):
    """escape.choose_twist: creeping away from walls without touching them."""

    FOOTPRINT = (0.05, 0.115, 0.1)

    @staticmethod
    def wall(x0, y0, x1, y1, step=0.01):
        n = int(math.hypot(x1 - x0, y1 - y0) / step) + 1
        return np.linspace(x0, x1, n), np.linspace(y0, y1, n)

    def points(self, *walls):
        xs, ys = zip(*(self.wall(*w) for w in walls))
        return np.concatenate(xs), np.concatenate(ys)

    def test_clearance_sign(self):
        self.assertAlmostEqual(footprint_clearance([0.10], [0.0], *self.FOOTPRINT), 0.05)
        self.assertAlmostEqual(footprint_clearance([0.0], [0.15], *self.FOOTPRINT), 0.05)
        self.assertLess(footprint_clearance([0.0], [0.05], *self.FOOTPRINT), 0)

    def test_open_floor_takes_the_command(self):
        px, py = self.points((1.0, -1, 1.0, 1))
        self.assertEqual(choose_twist(px, py, self.FOOTPRINT, 0.05, 0.3), (0.05, 0.3))

    def test_nose_on_a_wall_cannot_go_on_or_turn_but_can_back_off(self):
        px, py = self.points((0.07, -0.5, 0.07, 0.5))  # bumper 2 cm from a wall
        self.assertEqual(choose_twist(px, py, self.FOOTPRINT, 0.05, 0.4), (-0.05, 0.0))
        self.assertEqual(choose_twist(px, py, self.FOOTPRINT, -0.05, 0.4)[0], -0.05)

    def test_off_centre_in_a_narrow_room_backs_out_with_a_gentle_turn(self):
        # the SIM case: back wall 0.13 m ahead, the left wall 0.05 m from the side, right 0.35 m
        px, py = self.points((0.13, -0.4, 0.13, 0.4), (-0.8, 0.15, 0.13, 0.15), (-0.8, -0.35, 0.13, -0.35))
        v, w = choose_twist(px, py, self.FOOTPRINT, -0.05, -0.4)  # back out, nose swinging right
        self.assertLess(v, 0)

    def test_no_turn_that_swings_a_corner_into_the_side_wall(self):
        px, py = self.points((-0.8, 0.11, 0.3, 0.11))  # a wall 1 cm from the left side
        # clockwise in place, the rear-left corner swings out to the left: refused
        self.assertNotEqual(choose_twist(px, py, self.FOOTPRINT, 0.0, -0.4), (0.0, -0.4))
        # reversing while turning clockwise swings it out too: it backs out straight instead
        self.assertEqual(choose_twist(px, py, self.FOOTPRINT, -0.05, -0.4), (-0.05, 0.0))

    def test_boxed_in_returns_none(self):
        px, py = self.points((0.06, -0.3, 0.06, 0.3), (-0.125, -0.3, -0.125, 0.3),
                             (-0.2, 0.11, 0.1, 0.11), (-0.2, -0.11, 0.1, -0.11))
        self.assertIsNone(choose_twist(px, py, self.FOOTPRINT, 0.05, 0.4))


class SpawnTests(unittest.TestCase):
    """START=random / hidden for `make sim` (scripts/spawn.py)."""

    def test_same_seed_same_pose(self):
        g, t = SimArena.geometry, SimArena.task
        for mode in ("random", "hidden"):
            self.assertEqual(spawn.resolve_start(mode, 7, g, t)[0], spawn.resolve_start(mode, 7, g, t)[0])
        self.assertEqual(spawn.resolve_start("A", "", g, t)[0], list(t["start"]["pose_arena"]))
        x, y = t["start"]["pose_arena"][:2]
        self.assertEqual(spawn.resolve_start(f"{x},{y},0.5", "", g, t)[0], [x, y, 0.5])
        with self.assertRaises(ValueError):
            spawn.resolve_start("0.1,0.1,0", "", g, t)  # inside the perimeter wall

    def test_spawns_are_free_outside_the_rooms_and_hidden_sees_no_sign(self):
        g, t = SimArena.geometry, SimArena.task
        # start A looks straight into the middle room: that is what made it easy
        self.assertTrue(spawn.visible_signs(g, t, *t["start"]["pose_arena"][:2]))
        for mode in ("random", "hidden"):
            for seed in range(200):
                x, y, _ = spawn.resolve_start(mode, seed, g, t)[0]
                self.assertGreaterEqual(spawn.clearance(g, x, y) + 1e-9, spawn.spawn_clearance(g))
                self.assertLess(y, spawn.room_line_y(g))
                # free on the shipped map: no more cost than at the spawn clearance less one cell
                # (rasterised walls reach up to a cell into the free side)
                limit = nav_cost(spawn.spawn_clearance(g) - SimArena.grid.resolution)
                self.assertLessEqual(SimArena.costmap.value(*SimArena.world([x, y, 0.0])[:2]), limit, (mode, seed))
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


def simulated_detection(grid, pose, marker, facing, *, coverage=None):
    """Test range, camera bearing and incidence independently from the lens centre."""
    s = SimArena.coverage if coverage is None else coverage
    origin = camera_xy(*pose)
    d = marker - np.asarray(origin)
    dist = float(np.linalg.norm(d))
    if not s.min_range <= dist <= s.max_range:
        return False
    bearing = wrap(math.atan2(d[1], d[0]) - pose[2])
    frontal = float(np.dot(-d / dist, facing))
    if s.marker_half_m > 0:
        edge = s.half_left_rad if bearing >= 0 else s.half_right_rad
        if abs(bearing) > edge - math.atan(s.marker_half_m / dist):
            return False
    return (abs(bearing) <= 0.5 * s.hfov_rad * s.fov_fraction
            and frontal >= math.cos(math.radians(s.max_incidence_deg)) - 1e-12
            and line_of_sight(grid, origin, marker))


class LiveMap:
    """The SIM map as SLAM builds it: only cells the LiDAR has swept are known.

    progressive=False is the whole map from the start (the earlier tests). With
    progressive=True, rooms only become room-like pockets once they are mapped,
    as in a real run, so most stops come from the safety net.
    """
    LIDAR_RANGE = 3.5
    ANGLES = np.radians(np.arange(0.0, 360.0, 1.0))

    def __init__(self, progressive: bool):
        self.truth, self.progressive = SimArena.grid, progressive
        self.known = np.zeros(self.truth.data.shape, dtype=bool)
        self._grid = self._costmap = None

    def scan(self, x, y):
        if not self.progressive:
            return
        t = self.truth
        r = np.arange(t.resolution / 2, self.LIDAR_RANGE + 1e-9, t.resolution / 2)
        ix, iy = t.to_cell(x + np.cos(self.ANGLES)[:, None] * r, y + np.sin(self.ANGLES)[:, None] * r)
        inside = t.inside(ix, iy)
        vals = np.full(ix.shape, -1, dtype=np.int16)
        vals[inside] = t.data[iy[inside], ix[inside]]
        block = (vals >= t.occupied_threshold) | (vals < 0)
        first = np.where(block.any(axis=1), block.argmax(axis=1), len(r) - 1)
        swept = (np.arange(len(r))[None, :] <= first[:, None]) & inside & (vals >= 0)  # free run + hit
        if not self.known[iy[swept], ix[swept]].all():
            self.known[iy[swept], ix[swept]] = True
            self._grid = self._costmap = None

    @property
    def grid(self):
        if not self.progressive:
            return SimArena.grid
        if self._grid is None:
            t = self.truth
            self._grid = Grid(np.where(self.known, t.data, -1).astype(np.int16), t.resolution,
                              t.origin_x, t.origin_y)
        return self._grid

    @property
    def costmap(self):
        if not self.progressive:
            return SimArena.costmap
        if self._costmap is None:
            self._costmap = inflate(self.grid, **settings.costmap_kwargs(TUNING))
        return self._costmap


def in_fruit_room(xy, marker, facing, door, half_width):
    """True when xy stands on the floor of the room whose sign is (marker, facing): true SIM geometry."""
    d = np.asarray(xy) - marker
    depth, lateral = float(d @ facing), float(d @ np.array([-facing[1], facing[0]]))
    return 0.0 < depth < door and abs(lateral) < half_width


class SearchTests(unittest.TestCase):
    """Simulated runs of the exploration phase (perfect localisation, simple camera).

    goal_oriented=True is the current design: look into rooms from the corridor,
    and as soon as a sign is sighted go to its entrance and confirm it there.
    goal_oriented=False is the earlier full camera-coverage search, for comparison.
    """

    def run_search(self, start, goal_oriented=True, max_stops=30, progressive=False, method=None,
                   missed=None):
        """missed: id of a sign the camera fails to read until its room's door has been looked through."""
        method = method or SimArena.room_look
        live = LiveMap(progressive)
        truth = SimArena.grid
        markers = {mid: (station, m, n) for station, (mid, m, n) in SimArena.markers().items()}
        coverage = CameraCoverage(truth.resolution, SimArena.coverage)
        sighted, confirmed, stops = set(), {}, []
        unread = {missed} - {None}
        boxes = {}  # marker id -> RoomBox of a confirmed sign (the live node keeps the same)
        state = {"pose": tuple(start), "travelled": 0.0, "room_looks": [], "explore": []}

        def look(pose, turning=False):
            live.scan(pose[0], pose[1])
            if not turning:  # the live node marks no coverage while turning (blurred frames)
                coverage.mark(live.grid, *camera_xy(*pose), pose[2])
            new = False
            for mid, (_, m, n) in markers.items():
                if mid not in sighted and mid not in unread and simulated_detection(truth, pose, m, n):
                    sighted.add(mid)
                    new = True
            return new

        def sweep(x, y, yaw0, yaw1, interrupt):
            turn = wrap(yaw1 - yaw0)
            for k in range(1, int(abs(turn) / math.radians(15)) + 1):
                yaw = yaw0 + math.copysign(k * math.radians(15), turn)
                if look((x, y, yaw), turning=True) and interrupt:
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

        steps = round(360 / CFG["mission"]["start_spin_step_deg"])
        for k in range(1, steps + 1):
            look((start[0], start[1], start[2] + k * 2 * math.pi / steps))
        failed, inspected, exited, looked, visited, passes = set(), [], [], [], [], 2
        turned, room_turn = [], CFG.get("room_turn") or {}
        state["exits"] = []
        while len(confirmed) < len(markers) and len(stops) < max_stops:
            pending = [mid for mid in sighted if mid not in confirmed and mid not in failed]
            if goal_oriented and pending:
                mid = min(pending, key=lambda i: np.linalg.norm(markers[i][1] - state["pose"][:2]))
                _, m, n = markers[mid]
                profile = SimArena.profile(live.grid, m, n)
                view = SimArena.view(live.grid, live.costmap, profile)
                stops.append(("confirm", markers[mid][0]))
                if view is None:
                    failed.add(mid)
                    continue
                pose = drive(view, interrupt=False)
                if simulated_detection(truth, pose, m, n):
                    confirmed[mid] = pose
                    box = room_box(profile)
                    if box is not None:
                        boxes[mid] = box
                else:
                    failed.add(mid)
                continue
            if not goal_oriented:
                confirmed.update({mid: None for mid in sighted})
                if len(confirmed) == len(markers):
                    break
            # a confirmed sign closes its room (the live node passes the same list)
            signs = [markers[mid][1:] for mid in confirmed] if goal_oriented else []
            if goal_oriented and method == "doors":
                door = next_door_look(coverage, live.grid, live.costmap, state["pose"][:2], SimArena.doors,
                                      inspected, signs=signs, room_boxes=list(boxes.values()), exited=exited)
                if room_turn.get("enabled") and (door is None or door.kind == "exit"):
                    spot = next_room_turn(live.grid, live.costmap, state["pose"][:2], SimArena.doors, turned,
                                          signs, list(boxes.values()), room_turn["max_cost"])
                    if spot is not None:
                        unread.clear()
                        turned.append(spot.door.key)
                        stops.append(("room-turn", spot.cost))
                        state["explore"].append(((spot.x, spot.y), set(confirmed)))
                        x, y, _ = state["pose"]
                        drive((spot.x, spot.y, math.atan2(spot.y - y, spot.x - x)), interrupt=True)

                        def waiting():
                            return any(mid not in confirmed and mid not in failed for mid in sighted)

                        def turn(_):
                            px, py, yaw = state["pose"]
                            state["pose"] = (px, py, wrap(yaw + math.radians(room_turn["step_deg"])))
                            return True

                        turn_around(round(360 / room_turn["step_deg"]), turn, lambda: look(state["pose"]), waiting)
                        continue
                if door is not None and door.kind == "exit" and room_unfinished(
                        coverage, live.grid, live.costmap, state["pose"][:2], SimArena.doors, visited,
                        signs=signs, room_boxes=list(boxes.values())):
                    door = None
                if door is not None:
                    (exited if door.kind == "exit" else inspected).append(door.door.key)
                    stops.append((door.kind, round(door.gain)))
                    if door.kind == "door":
                        state["room_looks"].append((door.x, door.y))
                    else:
                        state["exits"].append((door.x, door.y))
                    state["explore"].append(((door.x, door.y), set(confirmed)))
                    drive((door.x, door.y, door.yaw), interrupt=True)
                    if door.kind == "door":
                        looked.append(door.door.key)
                        if unread and _in_room(live.grid, door.door, markers[missed][1] + 0.1 * markers[missed][2]):
                            unread.clear()
                    continue
                unread.clear()
            elif goal_oriented:
                room = next_room_look(coverage, live.grid, live.costmap, state["pose"][:2], inspected,
                                      signs=signs)
                if room is not None:
                    inspected.append(room.centroid)
                    stops.append(("room", round(room.gain)))
                    state["room_looks"].append((room.x, room.y))
                    state["explore"].append(((room.x, room.y), set(confirmed)))
                    drive((room.x, room.y, room.yaw), interrupt=True)
                    continue
            by_doors = goal_oriented and method == "doors"
            done = (looked_rooms(coverage, live.grid, live.costmap, state["pose"][:2], SimArena.doors, looked)
                    if by_doors else None)
            nxt = coverage.next_view(live.grid, live.costmap, state["pose"][:2], mode="all", signs=signs,
                                     visited=visited if by_doors else (), looked=done,
                                     room_boxes=list(boxes.values()) if goal_oriented else ())
            if nxt is None:
                passes -= 1
                if not (by_doors and passes):
                    break
                for door in detect_doors(live.grid, SimArena.doors):  # the node's forget_rooms()
                    coverage.forget(live.grid, door.room)
                for keys in (inspected, exited, looked, visited):
                    keys.clear()
                continue
            visited.append(nxt[:3])
            stops.append((nxt[5], round(nxt[3])))
            state["explore"].append((nxt[:2], set(confirmed)))
            drive(nxt[:3], interrupt=goal_oriented)
        if not goal_oriented and len(confirmed) == len(markers):
            # the earlier design then toured every entrance (Room 1 -> 2 -> 3) to read the signs
            for mid in sorted(markers, key=lambda i: markers[i][0]):
                _, m, n = markers[mid]
                view = SimArena.view(truth, SimArena.costmap, SimArena.profile(truth, m, n))
                stops.append(("tour", markers[mid][0]))
                drive(view, interrupt=False)
        self.room_looks = state["room_looks"]
        self.exits = state["exits"]
        self.explore_stops = state["explore"]  # (xy, marker ids confirmed when it was chosen)
        return confirmed, stops, state["travelled"]

    def starts(self):
        a = SimArena.task["start"]["pose_arena"]
        if ARENA == "practice":
            return [a, [1.0, 1.0, 0.0], [5.4, 1.0, math.pi], [a[0], 1.2, -math.pi / 2], [5.4, 3.2, math.pi]]
        # real: the corridor ends, the left bay and the front-middle room
        return [a, [0.35, 1.2, 0.0], [2.75, 1.5, math.pi], [a[0], 0.6, -math.pi / 2], [0.9, 1.6, 0.0]]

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

    def all_starts(self):
        hidden = [spawn.resolve_start("hidden", seed, SimArena.geometry, SimArena.task)[0] for seed in range(8)]
        return self.starts() + hidden

    def test_no_stop_inside_a_confirmed_room(self):
        """Once a sign is confirmed its room holds nothing more to find: no exploration stop on its floor.

        On a growing map, the room box also covers doorway cells outside the pocket.
        """
        rooms = {mid: (m, n, SimArena.door(s), SimArena.half_width(s)) for s, (mid, m, n) in SimArena.markers().items()}
        for progressive in (False, True):
            for start_arena in self.all_starts():
                self.run_search(SimArena.world(start_arena), progressive=progressive)
                for xy, confirmed in self.explore_stops:
                    for mid in confirmed:
                        self.assertFalse(in_fruit_room(xy, *rooms[mid]),
                                         f"stop {np.round(xy, 2)} inside the confirmed room of id {mid} "
                                         f"(start {np.round(start_arena, 2)}, progressive={progressive})")

    def test_search_with_a_growing_map(self):
        """As in a real run the map grows with the LiDAR; every start still confirms all 3 entrances."""
        for start_arena in self.all_starts():
            confirmed, stops, travelled = self.run_search(SimArena.world(start_arena), progressive=True)
            explore = sum(1 for s in stops if s[0] != "confirm")
            print(f"\ngrowing map, start {np.round(start_arena, 2)}: {explore} explore + "
                  f"{len(stops) - explore} confirm stops, {travelled:.1f} m")
            self.assertEqual(len(confirmed), 3, start_arena)

    def test_sign_missed_at_its_door_is_still_found(self):
        """A read that fails at the door (blur, glare) costs a second look, not the sign."""
        if SimArena.room_look != "doors":
            self.skipTest("door looks only")
        for start_arena in [self.starts()[i] for i in (0, 1, 3)]:
            for station, (mid, _, _) in SimArena.markers().items():
                confirmed, stops, travelled = self.run_search(SimArena.world(start_arena), progressive=True,
                                                              missed=mid, max_stops=60)
                print(f"\n{station} missed at its door, start {np.round(start_arena, 2)}: {len(stops)} stops, "
                      f"{travelled:.1f} m")
                self.assertEqual(len(confirmed), 3, (station, start_arena))

    def test_room_looks_stay_outside_the_fruit_rooms(self):
        """A room-look stop never stands inside a fruit room (behind its door line)."""
        rooms = [(mid, m, n, SimArena.door(s), SimArena.half_width(s)) for s, (mid, m, n) in SimArena.markers().items()]
        for start_arena in self.starts():
            self.run_search(SimArena.world(start_arena))
            for xy in self.room_looks:
                for mid, m, n, door, half in rooms:
                    d = np.asarray(xy) - m
                    depth, lateral = float(d @ n), float(d @ np.array([-n[1], n[0]]))
                    # practice: door line 1.68 m from the sign; the corridor core reaches ~0.3 m past it
                    inside = 0.0 < depth < door - 0.35 * SimArena.scale and abs(lateral) < half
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

    def room_starts(self):
        """Inside each room of the arena (arena frame): the three fruit rooms, the front rooms, the left bay."""
        k = 1.0 if ARENA == "real" else 2.0
        a = SimArena.task["start"]["pose_arena"]
        rooms = [[0.9, 2.55], [a[0], 2.55], [2.28, 2.55], [0.5, 0.45], [a[0], 0.45], [2.5, 0.45], [0.33, 1.5]]
        if ARENA != "real":  # the practice arena: the lab layout with XY doubled, B2 centred
            rooms = [[2 * x if x != a[0] else x, 2 * y] for x, y in rooms]
        return [[x, y, math.pi / 2] for x, y in rooms]

    def test_search_from_inside_every_room(self):
        """Start deep in a room, the corridor unmapped: leave by its door, then the door looks.

        With the door-midpoint method no look stands inside a sign's room: the side test
        must not put a stop on the room side of a door, also when the robot started there.
        """
        rooms = [(mid, m, n, SimArena.door(s), SimArena.half_width(s)) for s, (mid, m, n) in SimArena.markers().items()]
        for start_arena in self.room_starts():
            confirmed, stops, travelled = self.run_search(SimArena.world(start_arena), progressive=True)
            explore = sum(1 for s in stops if s[0] != "confirm")
            print(f"\nfrom inside a room, start {np.round(start_arena, 2)}: {explore} explore + "
                  f"{len(stops) - explore} confirm stops, {travelled:.1f} m\n  {stops}")
            self.assertEqual(len(confirmed), 3, start_arena)
            if SimArena.room_look != "doors":
                continue
            for xy in self.room_looks:
                for mid, m, n, door, half in rooms:
                    self.assertFalse(in_fruit_room(xy, m, n, door - 0.05 * SimArena.scale, half),
                                     f"door look at {np.round(xy, 2)} inside the room of id {mid} "
                                     f"(start {np.round(start_arena, 2)})")

    def test_door_looks_against_room_looks(self):
        """The door-midpoint method against the earlier room looks, on the growing map."""
        totals = {}
        for method in ("doors", "pockets"):
            stops_n = metres = 0.0
            missed = []
            for start_arena in self.all_starts() + self.room_starts():
                confirmed, stops, travelled = self.run_search(SimArena.world(start_arena), progressive=True,
                                                              method=method)
                if len(confirmed) < 3:
                    missed.append(np.round(start_arena[:2], 2).tolist())
                stops_n += len(stops)
                metres += travelled
            totals[method] = (stops_n, metres, missed)
        n = len(self.all_starts() + self.room_starts())
        for method, name in (("doors", "door midpoints"), ("pockets", "room looks")):
            stops_n, metres, missed = totals[method]
            print(f"\n{n} starts, growing map, {name}: {stops_n:.0f} stops, {metres:.1f} m, "
                  f"{n - len(missed)}/{n} complete{f' (not from {missed})' if missed else ''}")
        self.assertEqual(totals["doors"][2], [])
        self.assertLessEqual(totals["doors"][0], totals["pockets"][0])



class DoorTests(unittest.TestCase):
    """doors.detect_doors on the whole SIM map."""

    def test_every_doorway_once_and_its_room_side(self):
        grid = SimArena.grid
        doors = detect_doors(grid, SimArena.doors)
        # three sign rooms, two front rooms and the middle front bay, the left bay
        self.assertEqual(len(doors), 7, [np.round(d.mid, 2) for d in doors])
        for station, (mid, m, n) in SimArena.markers().items():
            inside = m + 0.5 * SimArena.door(station) * n
            ix, iy = grid.to_cell(*inside)
            door = [d for d in doors if d.room[int(iy), int(ix)]]
            self.assertEqual(len(door), 1, station)
            d = door[0]
            # the door line lies across the room's mouth, the stop outside it, looking at the sign
            depth = float((d.mid - m) @ n)
            self.assertAlmostEqual(depth, SimArena.door(station), delta=0.12 * SimArena.scale + 0.05)
            self.assertGreater(float(d.out @ n), 0.9)
            view = d.mid + SimArena.doors.view_distances[0] * d.out
            self.assertFalse(in_fruit_room(view, m, n, SimArena.door(station), SimArena.half_width(station)))
            bearing = math.atan2(*(m - view)[::-1])
            self.assertLess(abs(wrap(bearing - math.atan2(-d.out[1], -d.out[0]))), math.radians(15))

    def test_room_turn_takes_the_roomiest_spot_of_each_room_once(self):
        grid, costmap, s = SimArena.grid, SimArena.costmap, SimArena.doors
        robot = SimArena.world(SimArena.task["start"]["pose_arena"])[:2]
        signs = [(m, n) for _, m, n in SimArena.markers().values()]
        reach, turned, rooms = reachable_mask(costmap, *robot), [], 0
        while (spot := next_room_turn(grid, costmap, robot, s, turned, signs)) is not None:
            ix, iy = grid.to_cell(spot.x, spot.y)
            self.assertTrue(spot.door.room[int(iy), int(ix)])
            self.assertLessEqual(spot.cost, 62)
            self.assertEqual(spot.cost, costmap.data[reach & spot.door.room].min())
            for m, n in signs:  # a room with a confirmed sign is done
                self.assertFalse(_in_room(grid, spot.door, m + 0.1 * n))
            turned.append(spot.door.key)
            rooms += 1
            self.assertLessEqual(rooms, 7)
        self.assertGreater(rooms, 0)
        self.assertIsNone(next_room_turn(grid, costmap, robot, s, max_cost=-1))

    def test_turn_around_looks_at_every_heading_and_stops_early(self):
        def run(answers, steps=24, sighted_after=99):
            headings, looks = [], []

            def turn(k):
                headings.append(k)
                return answers.pop(0) if answers else True

            made = turn_around(steps, turn, lambda: looks.append(1), lambda: len(looks) >= sighted_after)
            self.assertEqual(made[0], len(looks))
            return made, headings

        self.assertEqual(run([]), ((24, 0), list(range(1, 25))))
        self.assertEqual(run([], sighted_after=5)[0], (5, 0))
        self.assertEqual(run([True, False, True])[1][:4], [1, 2, 2, 3])  # a refused heading is tried again
        self.assertEqual(run([True, False, False, False]), ((1, 3), [1, 2, 2, 2]))

    @unittest.skipUnless(ARENA == "real", "SLAM maps recorded in the real-size SIM arena")
    def test_slam_maps_give_only_real_doorways(self):
        """SLAM maps from SIM runs (8 fps camera): LiDAR shadows leave pockets in room corners
        and gaps in wall faces that pass the jamb test; only the 7 doorways (or, on a first
        map, those already in view) may come out, each with a real room behind it."""
        maps = np.load(Path(__file__).parent / "data" / "sim_slam_maps.npz")
        for name in sorted(k for k in maps.files if not k.endswith(("_origin", "_doors"))):
            ox, oy, res = maps[name + "_origin"]
            grid = Grid(maps[name].astype(np.int16), float(res), float(ox), float(oy))
            doors = detect_doors(grid, SimArena.doors)
            self.assertEqual(len(doors), int(maps[name + "_doors"]),
                             (name, [(np.round(d.mid, 2), round(d.width, 2), round(d.room_area, 3)) for d in doors]))
            for d in doors:
                self.assertGreater(d.room_area, 0.07, name)
                self.assertGreater(d.width, 0.4, name)

if __name__ == "__main__":
    unittest.main(verbosity=2)
