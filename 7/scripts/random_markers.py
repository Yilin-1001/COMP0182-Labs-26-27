"""Random fruit-sign placements on reachable wall faces, drawn as a top-down map. ROS-free.

A sign may go on an outer wall (the perimeter_* boxes; --all-walls also allows
dividers and protrusions, whose faces inside a room are hard to see from the door),
where the robot can drive up to it and look at it head-on. The faces are found from
the arena's wall boxes:

  1. reachable floor: a grid point is free when the robot's inscribed radius
     (body_radius_m + body_clearance_m from the arena's Nav2 tuning) clears every
     wall; flood-fill the free points from start A
  2. wall faces: sides of wall boxes not covered by another box, joined where
     boxes touch; a face must be at least one board plus margins long
  3. a board centre on a face is allowed when a point straight in front of it,
     VIEW_MIN_M..VIEW_MAX_M from the wall, is reachable floor with VIEW_MARGIN_M
     more clearance than the robot needs (room for Nav2 to stop there), and the
     strip between that point and the whole board is free of walls (line of sight)

Each sign gets its own room, drawn uniformly from the rooms with any allowed wall
(ROOMS: the three front and three rear rooms; everything else is the corridor, the
open floor around start A with the side bays, which counts as one more room), so the
narrow middle rooms come up as often as the wide ones. Within its room the board is
drawn uniformly over the allowed face length; boards are at least --min-separation
apart, BOARD_OFFSET_M off the wall (as in the fixed task file). A sign is in the
room that holds the floor just in front of it.

  python3 scripts/random_markers.py --arena real --seed 3
  python3 scripts/random_markers.py --arena real --seed 1 --count 6   # one sheet, seeds 1..6
  python3 scripts/random_markers.py --arena real --seed 3 --task-out .sim_markers.yaml

--task-out writes the arena's SIM task file with these placements, for
sim.launch.py task_config:= (make sim MARKERS=random does this).
"""

import argparse
import copy
import json
import math
import random
import secrets
import sys
from collections import deque
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arenas import LAB, arena_files, arena_name  # noqa: E402

GRID_M = 0.01            # reachability grid and face sampling step
BOARD_OFFSET_M = 0.02    # board centre off the wall face (the fixed task files use 0.02)
END_MARGIN_M = 0.03      # board edge to face end (an inner corner or an opening)
VIEW_MIN_M = 0.30        # the robot must be able to stand this far ...
VIEW_MAX_M = 1.00        # ... up to this far straight in front of the board
VIEW_MARGIN_M = 0.05     # extra clearance at that viewing point, over the inscribed radius
NAV_TUNING = {"practice": LAB / "config/nav_tuning.yaml", "real": LAB / "config/nav_tuning_real.yaml"}
ROOM_RGBA = (0.70, 0.62, 0.86, 0.35)      # light purple
CORRIDOR_RGBA = (1.00, 0.80, 0.50, 0.35)  # light orange
REACH_COLOUR = "#2e7d32"
FRUIT_COLOUR = {"banana": "#d9a400", "apple": "#2ca02c", "strawberry": "#d62728"}
OUT_DIR = LAB / "docs/figures/random_markers"
OUTER_WALL_PREFIX = "perimeter"
CORRIDOR = "corridor"
# Rooms as unions of arena-frame boxes [x0, y0, x1, y1]; the rest of the floor is the
# corridor. A room's door line is where its dividers end (front y 1.0 / rear y 2.0 in
# the real arena). The floor beside a protrusion, facing the corridor, is not a room:
# the side bays between protrusions are corridor.
ROOMS = {
    "real": {
        "rear_left": [[0.17, 2.085, 1.17, 2.83], [0.67, 2.0, 1.17, 2.085]],
        "rear_mid": [[1.34, 2.0, 1.84, 2.83]],
        "rear_right": [[2.01, 2.085, 3.01, 2.83], [2.01, 2.0, 2.51, 2.085]],
        "front_left": [[0.17, 0.17, 1.17, 0.7], [0.67, 0.7, 1.17, 1.0]],
        "front_mid": [[1.34, 0.17, 1.84, 1.0]],
        "front_right": [[2.01, 0.17, 3.01, 0.915], [2.01, 0.915, 2.51, 1.0]],
    },
    "practice": {
        "rear_left": [[0.3, 4.34, 2.35, 5.6], [1.4, 3.9, 2.35, 4.34]],
        "rear_mid": [[2.65, 3.9, 3.7, 5.6]],
        "rear_right": [[4.0, 4.34, 6.05, 5.6], [4.0, 3.9, 5.0, 4.34]],
        "front_left": [[0.3, 0.3, 2.35, 1.6], [1.4, 1.6, 2.35, 2.0]],
        "front_mid": [[2.65, 0.3, 3.7, 2.0]],
        "front_right": [[4.0, 0.3, 6.05, 1.6], [4.0, 1.6, 5.0, 2.0]],
    },
}


def room_of(arena, x, y):
    for name, boxes in ROOMS[arena].items():
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes):
            return name
    return CORRIDOR


def load(arena):
    files = arena_files(arena)
    geometry = json.loads(files["geometry"].read_text())
    task = yaml.safe_load(files["task"].read_text())
    tuning = yaml.safe_load(NAV_TUNING[arena].read_text())
    radius = float(tuning["body_radius_m"]) + float(tuning["body_clearance_m"])
    return geometry, task, radius


def rects(geometry):
    return np.array([w["bounds_m"] for w in geometry["walls"]], dtype=float)


def clearance_grid(boxes, xs, ys):
    """Distance from each grid point to the nearest wall box (0 inside one)."""
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    best = np.full(X.shape, np.inf)
    for x0, y0, x1, y1 in boxes:
        dx = np.maximum(np.maximum(x0 - X, 0.0), X - x1)
        dy = np.maximum(np.maximum(y0 - Y, 0.0), Y - y1)
        best = np.minimum(best, np.hypot(dx, dy))
    return best


def reachable_floor(geometry, start, radius):
    """Grid axes, wall clearance per point, and a mask of the points the robot centre
    can reach from start."""
    w, h = geometry["arena_size_m"]
    xs = np.arange(0.0, w + GRID_M / 2, GRID_M)
    ys = np.arange(0.0, h + GRID_M / 2, GRID_M)
    clear = clearance_grid(rects(geometry), xs, ys)
    free = clear >= radius
    seed = (int(round(start[0] / GRID_M)), int(round(start[1] / GRID_M)))
    if not free[seed]:
        raise ValueError(f"Start {start[:2]} is not free for a robot of radius {radius} m")
    mask = np.zeros_like(free)
    mask[seed] = True
    queue = deque([seed])
    while queue:
        i, j = queue.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b] and not mask[a, b]:
                mask[a, b] = True
                queue.append((a, b))
    return xs, ys, clear, mask


def inside_any(boxes, x, y, eps=1e-9):
    return bool(np.any((boxes[:, 0] + eps < x) & (x < boxes[:, 2] - eps)
                       & (boxes[:, 1] + eps < y) & (y < boxes[:, 3] - eps)))


def wall_faces(geometry):
    """Exposed wall faces: dicts with the outward normal, the line and the [a, b] span along it."""
    boxes = rects(geometry)
    names = [w["name"] for w in geometry["walls"]]
    samples = {}  # (normal, line) -> list of (along, wall name)
    for (x0, y0, x1, y1), name in zip(boxes, names):
        sides = (((-1, 0), x0, y0, y1), ((1, 0), x1, y0, y1), ((0, -1), y0, x0, x1), ((0, 1), y1, x0, x1))
        for normal, line, lo, hi in sides:
            for t in np.arange(lo + GRID_M / 2, hi, GRID_M):
                if normal[0]:
                    px, py = line + normal[0] * GRID_M / 2, t
                else:
                    px, py = t, line + normal[1] * GRID_M / 2
                if not inside_any(boxes, px, py):
                    samples.setdefault((normal, round(line, 4)), []).append((round(t, 4), name))
    faces = []
    for (normal, line), pts in samples.items():
        pts.sort()
        run = [pts[0]]
        for p in pts[1:] + [None]:
            if p is not None and p[0] - run[-1][0] <= GRID_M * 1.5:
                run.append(p)
                continue
            walls = sorted({n for _, n in run})
            faces.append({"normal": normal, "line": line, "a": run[0][0] - GRID_M / 2,
                          "b": run[-1][0] + GRID_M / 2, "walls": walls})
            if p is not None:
                run = [p]
    return faces


def face_point(face, t, off=0.0):
    nx, ny = face["normal"]
    if nx:
        return face["line"] + nx * off, t
    return t, face["line"] + ny * off


def allowed_spans(geometry, faces, grid, board, view_clear):
    """Per face, the board-centre positions (along the face) that the robot can view head-on."""
    xs, ys, clear, mask = grid
    half = board / 2 + END_MARGIN_M

    def cell(x, y):
        i, j = int(round(x / GRID_M)), int(round(y / GRID_M))
        return (i, j) if 0 <= i < len(xs) and 0 <= j < len(ys) else None

    out = []
    for face in faces:
        good = []
        for t in np.arange(face["a"] + half, face["b"] - half + 1e-9, GRID_M):
            # walk out from the board; the board's centre and both edges must stay in sight
            for d in np.arange(2 * GRID_M, VIEW_MAX_M + 1e-9, GRID_M):
                rays = [cell(*face_point(face, t + k * board / 2, d)) for k in (-1, 0, 1)]
                if any(c is None or clear[c] <= 0.0 for c in rays):
                    break
                c = rays[1]
                if d >= VIEW_MIN_M - 1e-9 and mask[c] and clear[c] >= view_clear:
                    good.append(round(float(t), 4))
                    break
        if good:
            out.append({**face, "allowed": good})
    return out


def draw_placements(arena, spans, task, rng, min_sep, distinct_faces, tries=20000):
    """One board per marker ID, each in a different room drawn uniformly from the rooms
    with an allowed wall, then uniform over that room's allowed face length; min_sep apart."""
    by_room = {}
    for k, s in enumerate(spans):
        for t in s["allowed"]:
            by_room.setdefault(room_of(arena, *face_point(s, t, 0.05)), []).append((k, t))
    placements = task["markers"]["placements"]
    stations = list(placements)
    rooms = sorted(by_room)
    if len(rooms) < len(stations):
        raise ValueError(f"Only {len(rooms)} rooms have a usable wall for {len(stations)} signs")
    z = float(next(iter(placements.values()))["position_arena_m"][2])
    for _ in range(tries):
        drawn = [(*rng.choice(by_room[room]), room) for room in rng.sample(rooms, len(stations))]
        picks = [(k, t) for k, t, _ in drawn]
        pos = [face_point(spans[k], t, BOARD_OFFSET_M) for k, t in picks]
        if distinct_faces and len({k for k, _ in picks}) < len(picks):
            continue
        if all(math.dist(pos[a], pos[b]) >= min_sep
               for a in range(len(pos)) for b in range(a + 1, len(pos))):
            break
    else:
        raise ValueError(f"Could not place {len(stations)} signs {min_sep} m apart, one per room")
    out = {}
    for station, (k, t, room), (x, y) in zip(stations, drawn, pos):
        face = spans[k]
        marker_id = int(placements[station]["id"])
        out[station] = {
            "id": marker_id,
            "fruit": task["marker_id_to_fruit"][marker_id],
            "position_arena_m": [round(float(x), 3), round(float(y), 3), z],
            "facing_yaw_arena_rad": round(math.atan2(face["normal"][1], face["normal"][0]), 6),
            "wall": "+".join(face["walls"]),
            "room": room,
        }
    return out


def generate(arena, seed, min_sep=0.5, distinct_faces=False, all_walls=False):
    geometry, task, radius = load(arena)
    start = [float(v) for v in task["start"]["pose_arena"]]
    grid = reachable_floor(geometry, start, radius)
    board = float(task["markers"]["board_size_m"])
    faces = wall_faces(geometry)
    if not all_walls:
        faces = [f for f in faces if all(w.startswith(OUTER_WALL_PREFIX) for w in f["walls"])]
    spans = allowed_spans(geometry, faces, grid, board, radius + VIEW_MARGIN_M)
    placements = draw_placements(arena, spans, task, random.Random(seed), min_sep, distinct_faces)
    return {"arena": arena, "seed": seed, "robot_radius_m": radius, "min_separation_m": min_sep,
            "walls": "all" if all_walls else "outer", "placements": placements}, (geometry, task, grid, spans)


def task_with(task, result):
    """The arena's task file with the random placements (and no fixed stations)."""
    out = copy.deepcopy(task)
    out["markers"]["placements"] = {
        station: {"id": p["id"], "position_arena_m": p["position_arena_m"],
                  "facing_yaw_arena_rad": p["facing_yaw_arena_rad"]}
        for station, p in result["placements"].items()}
    out.pop("stations", None)    # reference poses of the fixed signs: wrong for these
    out.pop("visit_order", None)
    return out


def write_task(path, task, result):
    header = (f"# random fruit signs: scripts/random_markers.py --arena {result['arena']} "
              f"--seed {result['seed']} ({result['walls']} walls)\n")
    rooms = "".join(f"#   {s}: {p['fruit']} in {p['room']} on {p['wall']}\n"
                    for s, p in result["placements"].items())
    Path(path).write_text(header + rooms + yaml.safe_dump(task_with(task, result), sort_keys=False))


def plot(ax, result, ctx, show_fixed=True, compact=False):
    from matplotlib.patches import FancyArrow, Rectangle

    geometry, task, (xs, ys, clear, mask), spans = ctx
    w, h = geometry["arena_size_m"]
    arena = result["arena"]
    extent = (xs[0] - GRID_M / 2, xs[-1] + GRID_M / 2, ys[0] - GRID_M / 2, ys[-1] + GRID_M / 2)
    # floor tint: rooms purple, corridor orange (one fruit each)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    in_room = np.zeros(X.shape, bool)
    for boxes in ROOMS[arena].values():
        for x0, y0, x1, y1 in boxes:
            in_room |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    tint = np.zeros(X.shape + (4,))
    tint[in_room & (clear > 0)] = ROOM_RGBA
    tint[~in_room & (clear > 0)] = CORRIDOR_RGBA
    ax.imshow(tint.transpose(1, 0, 2), origin="lower", extent=extent, interpolation="nearest", zorder=0)
    ax.contour(xs, ys, mask.T.astype(float), levels=[0.5], colors=REACH_COLOUR, linewidths=0.8,
               zorder=1)
    for x0, y0, x1, y1 in rects(geometry):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#555555", ec="none", zorder=1))
    if not compact:
        for name, boxes in ROOMS[arena].items():
            x0, y0, x1, y1 = boxes[0]
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, name.replace("_", "\n"), color="#5e35b1",
                    fontsize=7, ha="center", va="center", alpha=0.9, zorder=4)
        ax.text(task["start"]["pose_arena"][0], task["start"]["pose_arena"][1] - 0.3, CORRIDOR,
                color="#e65100", fontsize=8, ha="center", alpha=0.9, zorder=4)
    board = float(task["markers"]["board_size_m"])
    for s in spans:  # where a sign may go (board centres)
        ts = s["allowed"]
        runs, run = [], [ts[0]]
        for t in ts[1:]:
            if t - run[-1] > GRID_M * 1.5:
                runs.append(run)
                run = []
            run.append(t)
        runs.append(run)
        for r in runs:
            p, q = face_point(s, r[0], 0.035), face_point(s, r[-1], 0.035)
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#4c9be8", lw=1.2, alpha=0.7, zorder=2,
                    solid_capstyle="butt")
    if show_fixed:
        for spec in task["markers"]["placements"].values():
            x, y = spec["position_arena_m"][:2]
            ax.plot(x, y, marker="x", color="#999999", ms=6, mew=1.2, zorder=3)
    sx, sy, syaw = task["start"]["pose_arena"]
    ax.add_patch(FancyArrow(sx, sy, 0.18 * math.cos(syaw), 0.18 * math.sin(syaw), width=0.03,
                            head_width=0.09, head_length=0.07, color="black", zorder=5))
    ax.text(sx + 0.06, sy - 0.1, "A", fontsize=9 if compact else 11, weight="bold", zorder=5)
    for station, p in result["placements"].items():
        x, y = p["position_arena_m"][:2]
        yaw = p["facing_yaw_arena_rad"]
        fx, fy = math.cos(yaw), math.sin(yaw)
        colour = FRUIT_COLOUR.get(p["fruit"], "#333333")
        half = board / 2
        ax.plot([x - half * fy, x + half * fy], [y + half * fx, y - half * fx], color=colour,
                lw=5, solid_capstyle="butt", zorder=6)
        ax.add_patch(FancyArrow(x, y, 0.22 * fx, 0.22 * fy, width=0.02, head_width=0.07,
                                head_length=0.06, color=colour, zorder=6))
        lx, ly = x + 0.36 * fx, y + 0.36 * fy
        label = p["fruit"] if compact else station
        ax.text(lx, ly, label, color=colour, fontsize=7 if compact else 10, weight="bold",
                ha="center", va="center", zorder=7,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colour, lw=0.8, alpha=0.9))
    ax.set_xlim(-0.1, w + 0.1)
    ax.set_ylim(-0.1, h + 0.1)
    ax.set_aspect("equal")
    ax.set_title(f"{result['arena']} arena, seed {result['seed']}", fontsize=10 if compact else 12)
    if not compact:
        ax.set_xlabel("arena x (m)")
        ax.set_ylabel("arena y (m)  (rear rooms at the top)")
        ax.grid(True, lw=0.3, alpha=0.5)


def details(result):
    lines = []
    for station, p in result["placements"].items():
        x, y, z = p["position_arena_m"]
        lines.append(f"{station}  {p['fruit']} (id {p['id']})\n"
                     f"    x={x:.2f}  y={y:.2f}  z={z:.2f} m\n"
                     f"    facing {math.degrees(p['facing_yaw_arena_rad']):+.0f} deg\n"
                     f"    on {p['wall'].replace('+', ' + ')}\n"
                     f"    room: {p['room']}")
    return "\n\n".join(lines)


def legend(fig, **kw):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(fc="#555555", label="wall"),
               Patch(fc=ROOM_RGBA, label="room (front / rear): max one fruit"),
               Patch(fc=CORRIDOR_RGBA, label="corridor incl. side bays: max one fruit"),
               Line2D([], [], color=REACH_COLOUR, lw=1, label="edge of reachable floor (robot centre)"),
               Line2D([], [], color="#4c9be8", lw=1.5, label="allowed board centres"),
               Line2D([], [], color="#999999", marker="x", lw=0, label="current fixed signs"),
               Line2D([], [], color="black", marker=">", lw=0, label="start A")]
    handles += [Line2D([], [], color=c, lw=5, label=f"{f} sign, arrow = facing")
                for f, c in FRUIT_COLOUR.items()]
    fig.legend(handles=handles, fontsize=8, frameon=False, **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arena", default=None, help="practice or real (default: $ARENA, then practice)")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: a fresh one)")
    parser.add_argument("--count", type=int, default=1, help="draw this many layouts, seeds seed..seed+count-1")
    parser.add_argument("--min-separation", type=float, default=0.5, help="metres between board centres")
    parser.add_argument("--distinct-faces", action="store_true", help="one sign per wall face")
    parser.add_argument("--all-walls", action="store_true",
                        help="also allow divider and protrusion faces (default: outer walls only)")
    parser.add_argument("--task-out", type=Path, default=None,
                        help="also write the SIM task file with these placements (one layout only)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    args = parser.parse_args(argv)
    if args.task_out and args.count != 1:
        parser.error("--task-out needs --count 1")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arena = arena_name(args.arena)
    seed0 = secrets.randbelow(10**6) if args.seed is None else args.seed
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in range(seed0, seed0 + args.count):
        result, ctx = generate(arena, seed, args.min_separation, args.distinct_faces, args.all_walls)
        results.append((result, ctx))
        stem = args.out / f"{arena}_seed{seed}"
        stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        fig = plt.figure(figsize=(11, 7.2))
        ax = fig.add_axes([0.07, 0.08, 0.58, 0.86])
        plot(ax, result, ctx)
        fig.text(0.67, 0.93, details(result), va="top", ha="left", fontsize=9, family="monospace")
        legend(fig, loc="lower left", bbox_to_anchor=(0.665, 0.06), ncol=1)
        fig.savefig(stem.with_suffix(".png"), dpi=130)
        plt.close(fig)
        print(f"seed {seed}: {stem}.png")
        if args.task_out:
            write_task(args.task_out, ctx[1], result)
            print(f"task file: {args.task_out}")
        for station, p in result["placements"].items():
            x, y, _ = p["position_arena_m"]
            print(f"  {station} {p['fruit']:<10} id {p['id']:>2}  x={x:.2f} y={y:.2f} "
                  f"facing {math.degrees(p['facing_yaw_arena_rad']):+4.0f} deg  room {p['room']:<11} on {p['wall']}")
    if args.count > 1:
        cols = 3
        rows = math.ceil(args.count / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.3 * rows + 0.8), squeeze=False)
        for ax, (result, ctx) in zip(axes.flat, results):
            plot(ax, result, ctx, compact=True)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in list(axes.flat)[len(results):]:
            ax.axis("off")
        legend(fig, loc="lower center", ncol=4)
        fig.subplots_adjust(bottom=0.8 / (4.3 * rows + 0.8) + 0.04, wspace=0.05, hspace=0.12)
        sheet = args.out / f"{arena}_seeds{seed0}-{seed0 + args.count - 1}.png"
        fig.savefig(sheet, dpi=110)
        plt.close(fig)
        print(f"sheet: {sheet}")


if __name__ == "__main__":
    main()
