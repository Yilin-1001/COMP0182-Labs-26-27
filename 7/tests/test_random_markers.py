"""Random sign placements: on a wall face, facing open floor, apart, and a valid task. No ROS."""

import copy
import math
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "scripts"))
import random_markers as rm  # noqa: E402
from sim_assets import validate_task  # noqa: E402


class RandomMarkersTest(unittest.TestCase):
    def check(self, arena, seed):
        result, (geometry, task, grid, spans) = rm.generate(arena, seed)
        boxes = rm.rects(geometry)
        board = float(task["markers"]["board_size_m"])
        places = result["placements"]
        self.assertEqual({p["id"] for p in places.values()},
                         {p["id"] for p in task["markers"]["placements"].values()})
        for p in places.values():
            x, y, _ = p["position_arena_m"]
            fx, fy = math.cos(p["facing_yaw_arena_rad"]), math.sin(p["facing_yaw_arena_rad"])
            for k in (-0.49, 0.0, 0.49):  # board centre and edges (just inside: box seams are open)
                bx, by = x - k * board * fy, y + k * board * fx
                # wall just behind the board, open floor just in front of it
                self.assertTrue(rm.inside_any(boxes, bx - 0.03 * fx, by - 0.03 * fy), (arena, seed, p))
                self.assertFalse(rm.inside_any(boxes, bx + 0.01 * fx, by + 0.01 * fy), (arena, seed, p))
            self.assertTrue(p["wall"].startswith(rm.OUTER_WALL_PREFIX), p)  # outer walls only
            # its room is the one holding the floor in front of it
            self.assertEqual(p["room"], rm.room_of(arena, x + 0.05 * fx, y + 0.05 * fy))
        rooms = [p["room"] for p in places.values()]
        self.assertEqual(len(set(rooms)), len(rooms), (arena, seed, rooms))  # one fruit per room
        pos = [p["position_arena_m"][:2] for p in places.values()]
        for a in range(len(pos)):
            for b in range(a + 1, len(pos)):
                self.assertGreaterEqual(math.dist(pos[a], pos[b]), result["min_separation_m"])
        trial = copy.deepcopy(task)
        trial["markers"]["placements"] = {
            s: {"id": p["id"], "position_arena_m": p["position_arena_m"],
                "facing_yaw_arena_rad": p["facing_yaw_arena_rad"]} for s, p in places.items()}
        validate_task(trial)
        return result

    def test_real_arena(self):
        for seed in range(8):
            self.check("real", seed)

    def test_practice_arena(self):
        for seed in range(3):
            self.check("practice", seed)

    def test_fixed_signs_are_in_the_rear_rooms(self):
        # the course's three signs sit one per rear room: checks the room boxes
        for arena in ("real", "practice"):
            _, task, _ = rm.load(arena)
            rooms = [rm.room_of(arena, *spec["position_arena_m"][:2])
                     for spec in task["markers"]["placements"].values()]
            self.assertEqual(rooms, ["rear_left", "rear_mid", "rear_right"], arena)

    def test_seed_is_repeatable(self):
        self.assertEqual(self.check("real", 5), self.check("real", 5))

    def test_line_of_sight_excludes_the_left_slot(self):
        # real arena: the 0.33 m slot left of left_front_return (x 0.17-0.50, y 0.87-1.37)
        # is reachable only along a 1 cm strip; no head-on view, so no sign on its floor face
        _, (_, _, _, spans) = rm.generate("real", 0, all_walls=True)
        for s in spans:
            if s["normal"] == (0, 1) and abs(s["line"] - 0.87) < 1e-6:
                self.assertTrue(all(t > 0.5 or t < 0.17 for t in s["allowed"]), s["allowed"])


if __name__ == "__main__":
    unittest.main()
