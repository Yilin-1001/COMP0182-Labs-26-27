"""Random sign placements: on a wall face, facing open floor, apart, and a valid task. No ROS."""

import collections
import math
import random
from pathlib import Path
import sys
import unittest

import yaml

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
        trial = rm.task_with(task, result)  # what make sim MARKERS=random loads
        validate_task(yaml.safe_load(yaml.safe_dump(trial)))
        self.assertNotIn("stations", trial)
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

    def test_narrow_rooms_are_drawn_as_often(self):
        # rooms are drawn first, so the 0.5 m middle rooms are not starved by their short walls
        _, (_, task, _, spans) = rm.generate("real", 0)
        counts = collections.Counter()
        for seed in range(400):
            placed = rm.draw_placements("real", spans, task, random.Random(seed), 0.5, False)
            counts.update(p["room"] for p in placed.values())
        share = {room: n / sum(counts.values()) for room, n in counts.items()}
        self.assertEqual(len(share), 7, share)  # six rooms and the corridor
        for room in ("front_mid", "rear_mid"):
            self.assertGreater(share[room], 0.10, share)

    def test_seed_is_repeatable(self):
        self.assertEqual(self.check("real", 5), self.check("real", 5))

    def test_line_of_sight_excludes_the_left_slot(self):
        # real arena: the 0.31 m slot left of left_front_return (x 0.18-0.49, y 0.88-1.37)
        # is reachable only along a 1 cm strip; no head-on view, so no sign on its floor face
        _, (_, _, _, spans) = rm.generate("real", 0, all_walls=True)
        for s in spans:
            if s["normal"] == (0, 1) and abs(s["line"] - 0.88) < 1e-6:
                self.assertTrue(all(t > 0.49 or t < 0.18 for t in s["allowed"]), s["allowed"])


if __name__ == "__main__":
    unittest.main()
