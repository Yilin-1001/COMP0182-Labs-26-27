"""Balanced SIM trial design for the blind search: sign layouts and hidden starts.

Every case puts the three fruit signs in three different regions of the real arena
(the six rooms and the corridor) on outer walls, as scripts/random_markers.py does,
and spawns the robot where no sign can be seen (scripts/spawn.py "hidden").
Instead of drawing at random, the cases are balanced:

* regions: each of the C(7, 3) = 35 region triples once per cycle, so every region
  holds a sign in 15 cases per cycle;
* target: banana (config/sim_mission.yaml) is the target; each region holds it in
  5 cases per cycle (the second cycle prefers another region of the same triple);
* cells: the kind of wall within a region, used about equally often:
    back_door    the wall facing the door, in line with the doorway (door entrance)
    back_offset  the same wall, beside the doorway (L-shaped rooms only)
    back         the wall facing the door of a narrow middle room
    side         a side wall of an L-shaped room (read head-on by REVISIT)
    bay_left/right  the corridor's side bays
  the position along the wall is uniform within the cell; signs stay min_sep apart;
* apple and strawberry share the other two regions evenly;
* start: hidden, in one of six zones (the three front rooms; the corridor left,
  middle and right) and one of eight 45 degree heading sectors, both used evenly
  (a zone from which a sign is visible is skipped for that case).

Cases are numbered in run order: cycle 1 (shuffled), then cycle 2 (shuffled), so a
run stopped after 35 cases still covers every region triple. Writes design.json,
design.csv and tasks/case_NN.yaml (make sim MARKERS=<that file> START=x,y,yaw).

  python3 scripts/trial_design.py [--cycles 2] [--seed 2026] [--out DIR]
"""

import argparse
import csv
import itertools
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_markers as rm  # noqa: E402
import spawn  # noqa: E402
from arenas import LAB  # noqa: E402
from sim_assets import validate_task  # noqa: E402

ARENA = "real"
TARGET = "banana"
OUT_DIR = LAB / "docs/figures/random_trials/design"
REGIONS = ("corridor", "front_left", "front_mid", "front_right", "rear_left", "rear_mid", "rear_right")
ZONES = ("front_left", "front_mid", "front_right", "corridor_left", "corridor_mid", "corridor_right")
# (front_left and front_mid are narrower than the spawn clearance: no start there)
SECTORS = 8


def back_normal(region):
    return (0, -1) if region.startswith("rear") else (0, 1)


def cell_of(region, face, t):
    """Kind of wall position (see the module notes)."""
    n = tuple(int(round(v)) for v in face["normal"])
    if region == rm.CORRIDOR:
        return "bay_left" if n == (1, 0) else "bay_right"
    if n != back_normal(region):
        return "side"
    boxes = rm.ROOMS[ARENA][region]
    if len(boxes) == 1:
        return "back"
    x0, _, x1, _ = boxes[1]  # the doorway part of an L-shaped room
    return "back_door" if x0 <= t <= x1 else "back_offset"


def wall_cells():
    """{region: {cell: [(face, t), ...]}} of the allowed board centres on outer walls."""
    geometry, task, radius = rm.load(ARENA)
    start = [float(v) for v in task["start"]["pose_arena"]]
    grid = rm.reachable_floor(geometry, start, radius)
    faces = [f for f in rm.wall_faces(geometry) if all(w.startswith(rm.OUTER_WALL_PREFIX) for w in f["walls"])]
    spans = rm.allowed_spans(geometry, faces, grid, float(task["markers"]["board_size_m"]), radius + rm.VIEW_MARGIN_M)
    cells = {}
    for face in spans:
        for t in face["allowed"]:
            region = rm.room_of(ARENA, *rm.face_point(face, t, 0.05))
            cells.setdefault(region, {}).setdefault(cell_of(region, face, t), []).append((face, t))
    return geometry, task, cells


def zone_of(x, y):
    region = rm.room_of(ARENA, x, y)
    if region != rm.CORRIDOR:
        return region
    return "corridor_left" if x < 1.17 else "corridor_right" if x > 2.01 else "corridor_mid"


def assign_targets(triples, rng, cap, avoid=None):
    """One target region per triple, each region exactly cap times (avoid[i] if possible)."""
    for _ in range(10000):
        order = list(range(len(triples)))
        rng.shuffle(order)
        count, out = Counter(), [None] * len(triples)
        for i in order:
            options = [r for r in triples[i] if count[r] < cap]
            if not options:
                break
            if avoid and len(options) > 1:
                options = [r for r in options if r != avoid[i]] or options
            low = min(count[r] for r in options)
            out[i] = rng.choice([r for r in options if count[r] == low])
            count[out[i]] += 1
        else:
            return out
    raise RuntimeError("no balanced target assignment")


def build(cycles, seed, min_sep):
    rng = random.Random(seed)
    geometry, task, cells = wall_cells()
    missing = [r for r in REGIONS if r not in cells]
    if missing:
        raise ValueError(f"no usable outer wall in {missing}")
    triples = list(itertools.combinations(REGIONS, 3))
    cap = len(triples) * 3 // len(REGIONS) // 3  # 5: target cases per region per cycle
    stations = task["markers"]["placements"]
    fruit_of = {int(k): v for k, v in task["marker_id_to_fruit"].items()}
    station_of = {fruit_of[int(p["id"])]: s for s, p in stations.items()}
    z = float(next(iter(stations.values()))["position_arena_m"][2])

    # regions and targets per cycle
    plan, prev = [], None
    for c in range(cycles):
        targets = assign_targets(triples, rng, cap, prev)
        prev = targets
        order = list(range(len(triples)))
        rng.shuffle(order)
        plan += [(c + 1, triples[i], targets[i]) for i in order]

    # cells: target appearances round-robin, then the rest to the least used cell
    cell_count = {r: Counter({k: 0 for k in cells[r]}) for r in REGIONS}
    chosen = {}
    for role in ("target", "other"):
        for i, (_, triple, target) in enumerate(plan):
            for r in triple:
                if (r == target) != (role == "target"):
                    continue
                names = sorted(cells[r])
                low = min(cell_count[r][k] for k in names)
                pick = rng.choice([k for k in names if cell_count[r][k] == low])
                cell_count[r][pick] += 1
                chosen[(i, r)] = pick

    # fruit per region: apple / strawberry balanced per region
    fruit_count = {r: Counter() for r in REGIONS}
    cases = []
    for i, (cycle, triple, target) in enumerate(plan):
        others = [r for r in triple if r != target]
        a, b = others
        options = [("apple", "strawberry"), ("strawberry", "apple")]
        score = [fruit_count[a][fa] + fruit_count[b][fb] for fa, fb in options]
        fa, fb = options[score.index(min(score))] if score[0] != score[1] else rng.choice(options)
        fruits = {target: TARGET, a: fa, b: fb}
        for r, f in fruits.items():
            fruit_count[r][f] += 1

        # positions: uniform in the cell, min_sep apart
        for _ in range(5000):
            picks = {r: rng.choice(cells[r][chosen[(i, r)]]) for r in triple}
            pos = {r: rm.face_point(face, t, rm.BOARD_OFFSET_M) for r, (face, t) in picks.items()}
            if all(math.dist(pos[p], pos[q]) >= min_sep for p, q in itertools.combinations(triple, 2)):
                break
        else:
            raise ValueError(f"case {i + 1}: no layout {min_sep} m apart for {triple}")
        placements = {}
        signs = []
        for r in triple:
            face, t = picks[r]
            x, y = pos[r]
            station = station_of[fruits[r]]
            yaw = round(math.atan2(face["normal"][1], face["normal"][0]), 6)
            placements[station] = {"id": int(stations[station]["id"]), "position_arena_m": [round(float(x), 3), round(float(y), 3), z],
                                   "facing_yaw_arena_rad": yaw}
            signs.append({"station": station, "fruit": fruits[r], "region": r, "cell": chosen[(i, r)],
                          "wall": "+".join(face["walls"]), "x": round(float(x), 3), "y": round(float(y), 3),
                          "yaw": yaw})
        case_task = rm.task_with(task, {"placements": placements})
        validate_task(case_task)

        # start pool: the spawn points with the fewest signs in sight, 0 (hidden) where the
        # layout allows it; a sign on a corridor bay is in sight from almost everywhere
        seen = {p: len(spawn.visible_signs(geometry, case_task, *p))
                for p in spawn.candidates(geometry, case_task, "random")}
        fewest = min(seen.values())
        pool = {}
        for p, k in seen.items():
            if k == fewest:
                pool.setdefault(zone_of(*p), []).append(p)
        cases.append({"case": i + 1, "cycle": cycle, "regions": list(triple), "target_region": target,
                      "signs": signs, "pool": pool, "signs_in_sight": fewest, "task": case_task})

    # start zone: the most constrained cases first, each to its least used feasible zone;
    # then a heading sector, each used equally often
    zone_count = Counter()
    for c in sorted(cases, key=lambda c: (len(c["pool"]), rng.random())):
        low = min(zone_count[z_] for z_ in c["pool"])
        c["zone"] = rng.choice(sorted(z_ for z_ in c["pool"] if zone_count[z_] == low))
        zone_count[c["zone"]] += 1
    sectors = [k % SECTORS for k in range(len(cases))]
    rng.shuffle(sectors)
    half = math.pi / SECTORS
    for c, sector in zip(cases, sectors):
        sx, sy = rng.choice(c.pop("pool")[c["zone"]])
        syaw = round(math.remainder(sector * 2 * half + rng.uniform(-half, half), 2 * math.pi), 3)
        c["start"] = {"x": sx, "y": sy, "yaw": syaw, "zone": c.pop("zone"), "sector": sector,
                      "signs_in_sight": c.pop("signs_in_sight")}
    return cases


def write(cases, out, seed, min_sep):
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    for c in cases:
        path = out / "tasks" / f"case_{c['case']:02d}.yaml"
        head = (f"# trial design case {c['case']} (cycle {c['cycle']}, scripts/trial_design.py --seed {seed})\n"
                + "".join(f"#   {s['station']}: {s['fruit']} in {s['region']} ({s['cell']}) on {s['wall']}\n"
                          for s in c["signs"])
                + f"#   start {c['start']['x']},{c['start']['y']},{c['start']['yaw']} ({c['start']['zone']})\n")
        path.write_text(head + yaml.safe_dump(c["task"], sort_keys=False))
        c["task_file"] = str(path)
    meta = {"seed": seed, "min_separation_m": min_sep, "arena": ARENA, "target": TARGET,
            "cases": [{k: v for k, v in c.items() if k != "task"} for c in cases]}
    (out / "design.json").write_text(json.dumps(meta, indent=1) + "\n")
    with open(out / "design.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "cycle", "target_region", "start_x", "start_y", "start_yaw", "start_zone"]
                   + [f"{f}_{k}" for f in ("banana", "apple", "strawberry") for k in ("region", "cell", "x", "y")])
        for c in cases:
            by = {s["fruit"]: s for s in c["signs"]}
            st = c["start"]
            w.writerow([c["case"], c["cycle"], c["target_region"], st["x"], st["y"], st["yaw"], st["zone"]]
                       + [by[f][k] for f in ("banana", "apple", "strawberry") for k in ("region", "cell", "x", "y")])


def summary(cases):
    signs = [(s["region"], s["cell"]) for c in cases for s in c["signs"]]
    lines = ["signs per region/cell: " + ", ".join(f"{r}/{k} {n}" for (r, k), n in sorted(Counter(signs).items())),
             "target per region: " + ", ".join(f"{r} {n}" for r, n in sorted(Counter(c["target_region"] for c in cases).items())),
             "target per cell: " + ", ".join(f"{r}/{k} {n}" for (r, k), n in sorted(Counter(
                 (s["region"], s["cell"]) for c in cases for s in c["signs"] if s["fruit"] == TARGET).items())),
             "start zones: " + ", ".join(f"{z} {n}" for z, n in sorted(Counter(c["start"]["zone"] for c in cases).items())),
             "heading sectors: " + ", ".join(f"{s * 45} deg {n}" for s, n in sorted(Counter(c["start"]["sector"] for c in cases).items()))]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cycles", type=int, default=2, help="35 cases per cycle (default 2)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-separation", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    cases = build(args.cycles, args.seed, args.min_separation)
    write(cases, args.out, args.seed, args.min_separation)
    print(f"{len(cases)} cases in {args.out}")
    print(summary(cases))


if __name__ == "__main__":
    main()
