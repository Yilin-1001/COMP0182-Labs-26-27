"""Choose the SIM spawn pose: start A, a random pose, or a pose with no sign in sight.

Poses are [x, y, yaw] in the arena frame of the arena's geometry file (x right, y towards
the rear rooms; ARENA=practice is config/static/arena.json). Modes:

  A        the start in the task file (default)
  random   any free pose outside the sign rooms, any heading
  hidden   like random, but no sign can be seen from the spawn point, even after a
           full spin: the robot has to move before it can read anything
  x,y,yaw  an explicit arena pose, e.g. 1.0,1.0,0.0

The same mode and seed always give the same pose. Preview from the lab folder:

  python3 scripts/spawn.py hidden --seed 3
  python3 scripts/spawn.py hidden --count 10
  python3 scripts/spawn.py hidden --arena real
"""

import argparse
import json
import math
import random
import secrets
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
SPAWN_RECORD = LAB / ".sim_spawn.json"  # written by the SIM launch, read by AMCL and blind search

CLEARANCE_M = 0.45      # from any wall: clear of the Nav2 inflation, room for the start spin
                        # (an arena's spawn_clearance_m replaces it: small arenas need less)
GRID_STEP_M = 0.05      # candidate spacing
MAX_INCIDENCE_DEG = 75  # a sign seen more obliquely than this does not count as visible
MODES = ("A", "random", "hidden")


def _rects(geometry):
    return [w["bounds_m"] for w in geometry["walls"]]


def clearance(geometry, x, y):
    """Distance from (x, y) to the nearest wall box, 0 inside one."""
    best = math.inf
    for x0, y0, x1, y1 in _rects(geometry):
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        best = min(best, math.hypot(dx, dy))
    return best


def _segment_hits_rect(p, q, rect):
    """Liang-Barsky clip of segment p-q against an axis-aligned box."""
    x0, y0, x1, y1 = rect
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for d, lo, hi, s in ((dx, x0, x1, p[0]), (dy, y0, y1, p[1])):
        if abs(d) < 1e-12:
            if s < lo or s > hi:
                return False
            continue
        a, b = (lo - s) / d, (hi - s) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def room_line_y(geometry):
    """The sign rooms start where the rear dividers start."""
    return min(w["bounds_m"][1] for w in geometry["walls"] if w["name"].startswith("rear_divider"))


def _signs(task):
    board = float(task["markers"]["board_size_m"])
    for spec in task["markers"]["placements"].values():
        x, y = spec["position_arena_m"][:2]
        yaw = float(spec["facing_yaw_arena_rad"])
        yield (x, y), (math.cos(yaw), math.sin(yaw)), board


def visible_signs(geometry, task, x, y):
    """Signs with an unobstructed, not too oblique line of sight from (x, y), at any range."""
    out = []
    rects = _rects(geometry)
    for (sx, sy), (fx, fy), board in _signs(task):
        dx, dy = x - sx, y - sy
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        if (dx * fx + dy * fy) / dist < math.cos(math.radians(MAX_INCIDENCE_DEG)):
            continue
        # the centre or either edge of the board; start just in front of the board face
        for k in (-0.5, 0.0, 0.5):
            px = sx + 0.05 * fx - k * board * fy
            py = sy + 0.05 * fy + k * board * fx
            if not any(_segment_hits_rect((px, py), (x, y), r) for r in rects):
                out.append((sx, sy))
                break
    return out


def spawn_clearance(geometry):
    return float(geometry.get("spawn_clearance_m", CLEARANCE_M))


def candidates(geometry, task, mode):
    """Free arena positions allowed for the mode, on a GRID_STEP_M grid."""
    w, h = geometry["arena_size_m"]
    top = room_line_y(geometry)
    gap = spawn_clearance(geometry)
    out = []
    nx, ny = int(w / GRID_STEP_M), int(h / GRID_STEP_M)
    for i in range(nx + 1):
        for j in range(ny + 1):
            x, y = i * GRID_STEP_M, j * GRID_STEP_M
            if y > top - gap or clearance(geometry, x, y) < gap:
                continue
            if mode == "hidden" and visible_signs(geometry, task, x, y):
                continue
            out.append((round(x, 3), round(y, 3)))
    return out


def resolve_start(spec, seed, geometry, task):
    """Return (arena pose, record dict) for a start mode or an explicit 'x,y,yaw'."""
    spec = (spec or "A").strip()
    if spec == "A":
        pose = [float(v) for v in task["start"]["pose_arena"]]
        return pose, {"mode": "A", "seed": None, "pose_arena": pose}
    if spec in ("random", "hidden"):
        seed = secrets.randbelow(10**6) if seed is None or str(seed).strip() == "" else int(seed)
        rng = random.Random(seed)
        pool = candidates(geometry, task, spec)
        if not pool:
            raise ValueError(f"No free spawn pose for mode {spec!r}")
        x, y = rng.choice(pool)
        pose = [x, y, round(rng.uniform(-math.pi, math.pi), 3)]
        return pose, {"mode": spec, "seed": seed, "pose_arena": pose}
    try:
        pose = [float(v) for v in spec.split(",")]
    except ValueError:
        pose = []
    if len(pose) != 3 or not all(math.isfinite(v) for v in pose):
        raise ValueError(f"START must be one of {', '.join(MODES)} or x,y,yaw; got {spec!r}")
    gap = clearance(geometry, pose[0], pose[1])
    if gap < 0.2:
        raise ValueError(f"START {spec} is {gap:.2f} m from a wall; the robot needs at least 0.2 m")
    return pose, {"mode": "pose", "seed": None, "pose_arena": pose}


def write_record(record, world_pose, arena="practice"):
    SPAWN_RECORD.write_text(json.dumps(
        {**record, "arena": arena, "pose_world": [round(v, 4) for v in world_pose]}, indent=2))


def read_record():
    """The spawn of the last SIM launch, or None."""
    try:
        return json.loads(SPAWN_RECORD.read_text())
    except (OSError, ValueError):
        return None


def describe(record):
    x, y, yaw = record["pose_arena"]
    seed = f", seed {record['seed']}" if record.get("seed") is not None else ""
    if record.get("seed") is not None:
        again = f"START={record['mode']} SEED={record['seed']}"
    else:
        again = "START=A" if record["mode"] == "A" else f"START={x:g},{y:g},{yaw:g}"
    arena = record.get("arena", "practice")
    if arena != "practice":
        again = f"ARENA={arena} {again}"
    return (f"SIM spawn ({record['mode']}{seed}, {arena} arena): x={x:.2f} y={y:.2f} "
            f"yaw={math.degrees(yaw):.0f} deg; repeat with {again}")


def main():
    import sys
    sys.path.insert(0, str(LAB / "scripts"))
    from arenas import arena_files, arena_name
    from sim_assets import load_task

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", nargs="?", default="hidden")
    parser.add_argument("--seed", default="")
    parser.add_argument("--count", type=int, default=1, help="list this many seeds, from --seed (default 0)")
    parser.add_argument("--arena", default="", help="practice (default) or real")
    parser.add_argument("--task", help="default: the arena's SIM task file")
    args = parser.parse_args()
    arena = arena_name(args.arena)
    files = arena_files(arena)
    geometry = json.loads(files["geometry"].read_text())
    task = load_task(Path(args.task) if args.task else files["task"])
    if args.count > 1:
        first = int(args.seed or 0)
        for s in range(first, first + args.count):
            print(describe({**resolve_start(args.start, s, geometry, task)[1], "arena": arena}))
    else:
        print(describe({**resolve_start(args.start, args.seed, geometry, task)[1], "arena": arena}))
    if args.start in ("random", "hidden"):
        print(f"{len(candidates(geometry, task, args.start))} candidate positions")


if __name__ == "__main__":
    main()
