"""Score the SIM trials (scripts/run_trials.py) and draw the summary figures.

A case succeeds when the blind search completes, confirms all three signs, each within
--max-error-m of its true position with the right fruit, and parks in the region that
holds the target (for a corridor bay: in the corridor, within 1 m of the sign).
Map poses are put into the arena frame with the SIM spawn pose (RTAB-Map's map
frame starts at the robot). Infrastructure failures are listed, not scored.

Writes trials.csv, summary.md and figures (PNG + PDF) to <runs>/../report/:
  coverage      test coverage on the map: how often each wall position held a sign,
                the 210 signs, the allowed start area and the 70 starts with headings
  results       outcome on the map: how each sign was confirmed, success per kind of
                wall, starts and parking poses by outcome (--compare: two runs side by side)
  markers.png   every sign position, by fruit and by how it was confirmed
  starts.png    every start pose with its heading, start zones and headings
  parks.png     every parking pose and its target sign
  cells.png     cases and successes per region / kind of wall
  times.png     search time per target region
  overview.png  one small map per case

  python3 scripts/trial_report.py [--runs DIR] [--compare OTHER_RUNS_DIR]
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import random_markers as rm  # noqa: E402
from arenas import LAB  # noqa: E402

DESIGN = LAB / "docs/figures/random_trials/design"
RUNS = LAB / "docs/figures/random_trials/runs"
# categorical slots 1-3 (all-pairs safe for maps), fixed order; status colours with shapes
FRUIT = {"banana": "#257de0", "apple": "#f47230", "strawberry": "#00b894"}
GOOD, BAD = "#0aac23", "#dc3c3d"
INK, INK2, WALL, ROOM, CORR = "#191919", "#666666", "#555555", "#e4e4e4", "#f6f6f6"
KIND_MARK = {"door": "o", "look": "^", "missed": "x"}
# room names where the starts do not cover them (front_right holds a start zone)
LABEL_XY = {"front_right": (2.26, 0.83)}


def label_xy(name):
    x0, y0, x1, y1 = rm.ROOMS["real"][name][0]
    return LABEL_XY.get(name, ((x0 + x1) / 2, (y0 + y1) / 2))


def to_arena(xy, spawn):
    sx, sy, syaw = spawn
    c, s = math.cos(syaw), math.sin(syaw)
    return sx + c * xy[0] - s * xy[1], sy + s * xy[0] + c * xy[1]


def clopper_pearson(k, n, conf=0.95):
    """Exact binomial confidence interval for k successes in n."""
    if n == 0:
        return 0.0, 1.0
    a = (1 - conf) / 2

    def cdf(p, k_):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k_ + 1))

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < a)
    high = 1.0 if k == n else solve(lambda p: cdf(p, k) > a)
    return low, high


def score(case, out, max_error):
    """One row per case: design, what happened, and whether it counts as a success."""
    row = {"case": case["case"], "cycle": case["cycle"], "target_region": case["target_region"],
           "start_zone": case["start"]["zone"], "start_x": case["start"]["x"], "start_y": case["start"]["y"],
           "start_yaw": case["start"]["yaw"], "signs_in_sight": case["start"]["signs_in_sight"]}
    for s in case["signs"]:
        row.update({f"{s['fruit']}_region": s["region"], f"{s['fruit']}_cell": s["cell"],
                    f"{s['fruit']}_x": s["x"], f"{s['fruit']}_y": s["y"]})
    oc_path = out / "outcome.json"
    if not oc_path.exists():
        row["state"] = "not run"
        return row
    oc = json.loads(oc_path.read_text())
    row["retries"] = len(oc.get("attempts", [])) - 1
    if oc["kind"] != "result":
        row.update(state="infra", error=oc.get("error"))
        return row
    res = json.loads((out / "result.json").read_text())
    spawn = res["sim_spawn"]["pose_arena"]
    log = (out / "blind.log").read_text(errors="replace")
    ok, notes = res.get("status") == "complete", []
    if not ok:
        notes.append(oc.get("error") or ("timed out" if oc.get("timed_out") else "stopped"))
    for s in case["signs"]:
        f = s["fruit"]
        e = res.get("entrances", {}).get(f)
        if e is None:
            row[f"{f}_kind"] = "missed"
            ok = False
            notes.append(f"{f} not confirmed")
            continue
        x, y = to_arena(e["sign_xy"], spawn)
        err = math.hypot(x - s["x"], y - s["y"])
        row.update({f"{f}_kind": e.get("kind", "door"), f"{f}_err_m": round(err, 3)})
        if err > max_error:
            ok = False
            notes.append(f"{f} {err:.2f} m off")
    park = res.get("park")
    if park:
        px, py = to_arena(park["measured_pose"], spawn)
        region = rm.room_of("real", px, py)
        target = next(s for s in case["signs"] if s["fruit"] == res["target_fruit"])
        right = region == target["region"]
        if target["region"] == rm.CORRIDOR:
            right = right and math.hypot(px - target["x"], py - target["y"]) <= 1.0
        row.update(park_x=round(px, 3), park_y=round(py, 3), park_region=region, park_method=park["method"],
                   park_ok=right)
        if not right:
            ok = False
            notes.append(f"parked in {region}")
    else:
        ok = False
    stops = res.get("stops", [])
    row.update(state="success" if ok else "failure", notes="; ".join(notes),
               explore_s=res.get("explore_s"), total_s=res.get("total_s"), blind_wall_s=oc.get("blind_wall_s"),
               stops=len(stops), door_stops=sum(s["tier"] in ("door", "exit") for s in stops),
               turn_stops=sum(s["tier"] == "room-turn" for s in stops),
               net_stops=sum(s["tier"].startswith("safety-net") for s in stops),
               revisits=len(re.findall(r"REVISIT \w+: seen", log)))
    return row


# ------------------------------------------------------------------ drawing
def base(ax, ctx, labels=True):
    from matplotlib.patches import Rectangle

    geometry, task, (xs, ys, clear, mask), _ = ctx
    w, h = geometry["arena_size_m"]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    in_room = np.zeros(X.shape, bool)
    for boxes in rm.ROOMS["real"].values():
        for x0, y0, x1, y1 in boxes:
            in_room |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    tint = np.ones(X.shape + (4,))
    tint[..., 3] = 0
    free = clear > 0
    for sel, hexc in ((in_room & free, ROOM), (~in_room & free, CORR)):
        tint[sel] = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0]
    ax.imshow(tint.transpose(1, 0, 2), origin="lower", interpolation="nearest", zorder=0,
              extent=(xs[0] - rm.GRID_M / 2, xs[-1] + rm.GRID_M / 2, ys[0] - rm.GRID_M / 2, ys[-1] + rm.GRID_M / 2))
    for x0, y0, x1, y1 in rm.rects(geometry):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=WALL, ec="none", zorder=1))
    if labels:
        for name, boxes in rm.ROOMS["real"].items():
            x0, y0, x1, y1 = boxes[0]
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, name.replace("_", " "), color=INK2, fontsize=7,
                    ha="center", va="center", zorder=2)
        ax.text(1.59, 1.25, "corridor", color=INK2, fontsize=7, ha="center", zorder=2)
    ax.set_xlim(-0.05, w + 0.05)
    ax.set_ylim(-0.05, h + 0.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def fruit_handles(pending=True):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, marker="s", lw=0, ms=8, label=f) for f, c in FRUIT.items()]
    hs += [Line2D([], [], color=INK, marker="o", lw=0, ms=7, mfc="none", label="confirmed from its entrance view"),
           Line2D([], [], color=INK, marker="^", lw=0, ms=7, mfc="none", label="confirmed head-on (REVISIT)"),
           Line2D([], [], color=INK, marker="x", lw=0, ms=7, label="not confirmed")]
    if pending:
        hs.append(Line2D([], [], color="#aaaaaa", marker="o", lw=0, ms=7, label="not run yet"))
    return hs


def sign_mark(ax, s, row, ms=7, inward=0.06):
    fx, fy = math.cos(s["yaw"]), math.sin(s["yaw"])
    x, y = s["x"] + inward * fx, s["y"] + inward * fy
    kind = row.get(f"{s['fruit']}_kind")
    if row.get("state") in ("success", "failure") and kind:
        ax.plot(x, y, KIND_MARK[kind], color=FRUIT[s["fruit"]], ms=ms, mfc="white" if kind != "missed" else None,
                mew=1.6, zorder=5)
    else:
        ax.plot(x, y, "o", color="#aaaaaa", ms=ms * 0.8, zorder=4)


def save(fig, path, dpi=150):
    """PNG for a quick look, vector PDF for the report."""
    fig.savefig(path.with_suffix(".png"), dpi=dpi)
    fig.savefig(path.with_suffix(".pdf"))


def cell_labels(ax, cases, rows, fontsize=6.5):
    """Kind of wall and successful / run cases, in white on the outer wall behind the signs."""
    cell_n, cell_ok, cell_xy = Counter(), Counter(), defaultdict(list)
    for c in cases:
        r = rows[c["case"]]
        for s in c["signs"]:
            key = (s["region"], s["cell"])
            if r["state"] in ("success", "failure"):
                cell_n[key] += 1
                cell_ok[key] += r["state"] == "success"
            cell_xy[key].append((s["x"], s["y"], s["yaw"]))
    for key, pts in cell_xy.items():
        x, y = np.mean([p[:2] for p in pts], axis=0)
        yaw = pts[0][2]
        x, y = x - 0.1 * math.cos(yaw), y - 0.1 * math.sin(yaw)
        vertical = abs(math.cos(yaw)) > 0.5
        sep = "  " if vertical else "\n"
        ax.text(x, y, f"{key[1].replace('_', ' ')}{sep}{cell_ok[key]}/{cell_n[key]}", fontsize=fontsize,
                color="white", ha="center", va="center", rotation=90 if vertical else 0, zorder=6)


def wall_density(cases, window=0.10):
    """Per allowed board position (1 cm apart along each outer wall face): the face and
    how many of the cases' signs lie within window / 2 of it on that face."""
    import trial_design

    _, _, cells = trial_design.wall_cells()
    signs = [s for c in cases for s in c["signs"]]
    out = []
    for region in cells.values():
        for samples in region.values():
            for face, t in samples:
                n = tuple(int(round(v)) for v in face["normal"])
                k = 0
                for s in signs:
                    if (int(round(math.cos(s["yaw"]))), int(round(math.sin(s["yaw"])))) != n:
                        continue
                    along, across = (s["y"], s["x"]) if n[0] else (s["x"], s["y"])
                    if abs(across - face["line"]) < 0.05 and abs(along - t) <= window / 2 + 1e-9:
                        k += 1
                out.append((face, t, k))
    return out


def fig_coverage(plt, cases, rows, ctx, path):
    """Test coverage: sign positions against the allowed wall positions, starts against the allowed area."""
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    import spawn

    geometry, task = ctx[0], ctx[1]
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_axes([0.01, 0.07, 0.66, 0.86])
    base(ax, ctx, labels=False)

    # wall band: how often each allowed board position held a sign (10 cm window)
    dens = wall_density(cases)
    top = max(k for *_, k in dens) or 1
    cmap = mpl.colors.LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#5fa3ee", "#1f63b8", "#0b3a75"])
    norm = mpl.colors.Normalize(vmin=1, vmax=top)
    for face, t, k in dens:
        nx, ny = face["normal"]
        colour = "#f2f2f2" if k == 0 else cmap(norm(k))
        if nx:  # vertical face: band in the wall, behind the face
            x0 = face["line"] - nx * 0.09 if nx > 0 else face["line"] + 0.02
            ax.add_patch(Rectangle((x0, t - 0.005), 0.07, 0.0101, fc=colour, ec="none", zorder=2))
        else:
            y0 = face["line"] - ny * 0.09 if ny > 0 else face["line"] + 0.02
            ax.add_patch(Rectangle((t - 0.005, y0), 0.0101, 0.07, fc=colour, ec="none", zorder=2))

    # allowed start area (spawn.py "random" grid) and the starts
    pool = spawn.candidates(geometry, task, "random")
    ax.plot([p[0] for p in pool], [p[1] for p in pool], "s", color="#d4d4d4", ms=2.2, mew=0, zorder=2)
    for c in cases:
        st = c["start"]
        ax.annotate("", (st["x"] + 0.17 * math.cos(st["yaw"]), st["y"] + 0.17 * math.sin(st["yaw"])),
                    (st["x"], st["y"]), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0), zorder=5)
        ax.plot(st["x"], st["y"], "o" if st["signs_in_sight"] == 0 else "s", color=INK, ms=4.5, mfc="white",
                mew=1.1, zorder=6)

    # signs: colour = fruit; the target (banana) filled, the other two hollow
    for c in cases:
        for s in c["signs"]:
            x, y = s["x"] + 0.06 * math.cos(s["yaw"]), s["y"] + 0.06 * math.sin(s["yaw"])
            target = s["fruit"] == "banana"
            ax.plot(x, y, "o", color=FRUIT[s["fruit"]], ms=5.5, mfc=FRUIT[s["fruit"]] if target else "white",
                    mew=1.4, zorder=5)

    # how often each region held the target, how often each start zone was used
    targets = Counter(c["target_region"] for c in cases)
    zones = Counter(c["start"]["zone"] for c in cases)
    for name in rm.ROOMS["real"]:
        extra = f", {zones[name]} starts" if zones[name] else ""
        ax.text(*label_xy(name), f"{name.replace('_', ' ')}\ntarget in {targets[name]}{extra}",
                color=INK2, fontsize=7.5, ha="center", va="center", zorder=3)
    for zone, (x, y) in {"corridor_left": (0.85, 1.93), "corridor_mid": (1.59, 1.93),
                         "corridor_right": (2.33, 1.93)}.items():
        ax.text(x, y, f"{zones[zone]} starts", color=INK2, fontsize=7.5, ha="center", va="center", zorder=3)
    ax.text(0.37, 1.2, f"corridor\ntarget in {targets[rm.CORRIDOR]}", color=INK2, fontsize=7.5, ha="center",
            va="center", zorder=3)
    n_signs = sum(len(c["signs"]) for c in cases)
    ax.set_title(f"Test coverage: {n_signs} signs on the allowed outer-wall positions and {len(cases)} start poses",
                 fontsize=11, color=INK)
    hs = [Line2D([], [], color=FRUIT["banana"], marker="o", lw=0, ms=6, label="banana (target)"),
          Line2D([], [], color=FRUIT["apple"], marker="o", mfc="white", lw=0, ms=6, label="apple"),
          Line2D([], [], color=FRUIT["strawberry"], marker="o", mfc="white", lw=0, ms=6, label="strawberry"),
          Line2D([], [], color=INK, marker="o", mfc="white", lw=0, ms=5, label="start, hidden (no sign in sight)"),
          Line2D([], [], color=INK, marker="s", mfc="white", lw=0, ms=5, label="start, 1 sign in sight"),
          Line2D([], [], color="#d4d4d4", marker="s", lw=0, ms=5, label="allowed start positions"),
          Line2D([], [], color="#f2f2f2", lw=5, label="allowed sign position, never used")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=8)

    cax = fig.add_axes([0.72, 0.14, 0.24, 0.025])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("wall band: signs within 10 cm of a position", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))

    polar = fig.add_axes([0.72, 0.48, 0.24, 0.36], projection="polar")
    sectors = Counter(c["start"]["sector"] for c in cases)
    theta = np.arange(8) * math.pi / 4
    polar.bar(theta, [sectors[k] for k in range(8)], width=math.pi / 4 * 0.85, color="#257de0", alpha=0.85)
    polar.set_xticks(theta)
    polar.set_xticklabels([f"{k * 45}°" for k in range(8)], fontsize=8, color=INK2)
    polar.tick_params(axis="y", labelsize=7, colors=INK2)
    polar.set_title("start headings: cases per 45° sector", fontsize=9, color=INK, pad=14)

    cells = Counter((s["region"], s["cell"]) for c in cases for s in c["signs"])
    lo, hi = min(cells.values()), max(cells.values())
    fig.text(0.72, 0.30, f"{len(cells)} kinds of wall position, {lo}-{hi} signs each\n"
             f"(narrow middle rooms: 1 kind, so 3x as many)\n"
             "every region the target in " + (f"{min(targets.values())} cases each" if len(set(targets.values())) == 1
                                              else f"{min(targets.values())}-{max(targets.values())} cases"),
             fontsize=8.5, color=INK, va="top")
    save(fig, path)
    plt.close(fig)


def draw_results(ax, cases, rows, ctx, title):
    base(ax, ctx, labels=False)
    for name in rm.ROOMS["real"]:
        ax.text(*label_xy(name), name.replace("_", " "), color=INK2, fontsize=7, ha="center", va="center", zorder=2)
    cell_labels(ax, cases, rows)
    for c in cases:
        r = rows[c["case"]]
        for s in c["signs"]:
            sign_mark(ax, s, r, ms=6)
        t = next(s for s in c["signs"] if s["fruit"] == "banana")
        if r["state"] == "failure":  # ring the target of a failed case
            ax.plot(t["x"] + 0.06 * math.cos(t["yaw"]), t["y"] + 0.06 * math.sin(t["yaw"]), "o", ms=13,
                    mfc="none", color=BAD, mew=1.5, zorder=6)
        if "park_x" in r:
            ok = r["park_ok"]
            ax.plot([r["park_x"], t["x"]], [r["park_y"], t["y"]], color="#aaaaaa", lw=0.5, zorder=3)
            ax.plot(r["park_x"], r["park_y"], "*" if ok else "x", color=GOOD if ok else BAD, ms=8 if ok else 7,
                    mew=1.5, zorder=6)
        st = c["start"]
        colour = {"success": GOOD, "failure": BAD}.get(r["state"], "#aaaaaa")
        ax.annotate("", (st["x"] + 0.14 * math.cos(st["yaw"]), st["y"] + 0.14 * math.sin(st["yaw"])),
                    (st["x"], st["y"]), arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9), zorder=5)
        ax.plot(st["x"], st["y"], "o", color=colour, ms=4, mfc=colour if r["state"] != "failure" else "white",
                mew=1.1, zorder=6)
    scored = [rows[c["case"]] for c in cases if rows[c["case"]]["state"] in ("success", "failure")]
    k, n = sum(r["state"] == "success" for r in scored), len(scored)
    if n:
        lo, hi = clopper_pearson(k, n)
        title += f": {k}/{n} successful ({100 * k / n:.1f} %, 95 % CI {100 * lo:.0f}-{100 * hi:.0f} %)"
    ax.set_title(title, fontsize=10.5, color=INK)


def results_handles():
    from matplotlib.lines import Line2D
    return fruit_handles(False) + [
        Line2D([], [], color=GOOD, marker="*", lw=0, ms=9, label="parked in the target's room"),
        Line2D([], [], color=BAD, marker="x", lw=0, ms=7, mew=1.5, label="parked elsewhere"),
        Line2D([], [], color=GOOD, marker="o", lw=0, ms=5, label="start, case successful"),
        Line2D([], [], color=BAD, marker="o", mfc="white", lw=0, ms=5, label="start, case failed"),
        Line2D([], [], color=BAD, marker="o", mfc="none", lw=0, ms=10, mew=1.5, label="target of a failed case")]


def fig_results(plt, panels, ctx, path):
    """Outcome on the map; panels = [(title, cases, rows), ...] side by side (same layouts)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(9.5 * len(panels), 9.6), squeeze=False)
    for ax, (title, cases, rows) in zip(axes[0], panels):
        draw_results(ax, cases, rows, ctx, title)
    fig.legend(handles=results_handles(), loc="lower center", ncol=6 if len(panels) > 1 else 4, frameon=False,
               fontsize=8)
    if len(panels) == 1:
        axes[0][0].text(0.5, -0.005, "wall text: kind of wall, successful / run cases with a sign there",
                        transform=axes[0][0].transAxes, ha="center", va="top", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.07 if len(panels) == 1 else 0.05, 1, 0.97))
    save(fig, path)
    plt.close(fig)


# ------------------------------------------------------------------ paper figure
P_OK, P_BAD = "#2f5d9e", "#d1352b"           # outcome: calm blue for success, red only for failure
P_WALL, P_ROOM, P_START = "#3c3c3c", "#ececec", "#dce8f5"
P_INK, P_INK2, P_RULE = "#1a1a1a", "#6b6b6b", "#c8c8c8"
REGION_NAME = {"corridor": "Corridor", "front_left": "Front left", "front_mid": "Front mid",
               "front_right": "Front right", "rear_left": "Rear left", "rear_mid": "Rear mid",
               "rear_right": "Rear right"}
WALL_KIND = {"back_door": "Facing the door", "back": "Facing the door", "back_offset": "Beside the doorway",
             "side": "Side wall", "bay_left": "Corridor bay", "bay_right": "Corridor bay"}


def paper_style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.edgecolor": P_INK, "xtick.color": P_INK, "ytick.color": P_INK,
        "axes.labelcolor": P_INK, "text.color": P_INK})


def panel_label(fig, ax, letter, title, dx=-0.02):
    box = ax.get_position()
    fig.text(box.x0 + dx, box.y1 + 0.012, letter, fontsize=9, fontweight="bold", va="bottom", ha="left")
    fig.text(box.x0 + dx + 0.022, box.y1 + 0.012, title, fontsize=7.5, va="bottom", ha="left")


def paper_map(ax, cases, rows, ctx):
    from matplotlib.patches import Rectangle
    import spawn

    geometry, task = ctx[0], ctx[1]
    w, h = geometry["arena_size_m"]
    for boxes in rm.ROOMS["real"].values():
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=P_ROOM, ec="none", zorder=0))
    step = spawn.GRID_STEP_M
    for x, y in spawn.candidates(geometry, task, "random"):  # allowed start area
        ax.add_patch(Rectangle((x - step / 2, y - step / 2), step, step, fc=P_START, ec="none", zorder=0.5))
    for x0, y0, x1, y1 in rm.rects(geometry):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=P_WALL, ec="none", zorder=1))

    scored = [c for c in cases if rows[c["case"]]["state"] in ("success", "failure")]
    # success per region as the target: room name and k / n
    tk, tn = Counter(), Counter()
    for c in scored:
        tn[c["target_region"]] += 1
        tk[c["target_region"]] += rows[c["case"]]["state"] == "success"
    # room name and score away from the sign walls and the starts
    spots = {"rear_left": (0.67, 2.42), "rear_mid": (1.59, 2.30), "rear_right": (2.51, 2.42),
             "front_left": (0.67, 0.56), "front_mid": (1.59, 0.62), "front_right": (2.22, 0.84),
             "corridor": (1.59, 1.10)}
    halo = dict(fc="white", ec="none", alpha=0.75, pad=0.6)
    for name, (x, y) in spots.items():
        bad = tk[name] < tn[name]
        score = dict(fontsize=8.5, fontweight="bold", color=P_BAD if bad else P_INK, zorder=6)
        if name == "corridor":
            ax.text(x - 0.03, y, REGION_NAME[name], fontsize=6.5, color=P_INK2, ha="right", va="center",
                    zorder=6, bbox=halo)
            ax.text(x + 0.03, y, f"{tk[name]}/{tn[name]}", ha="left", va="center", bbox=halo, **score)
            continue
        ax.text(x, y + 0.02, REGION_NAME[name], fontsize=6.5, color=P_INK2, ha="center", va="bottom", zorder=6)
        ax.text(x, y, f"{tk[name]}/{tn[name]}", ha="center", va="top", **score)

    # starts: position and heading
    for c in scored:
        st, ok = c["start"], rows[c["case"]]["state"] == "success"
        col = P_OK if ok else P_BAD
        ax.annotate("", (st["x"] + 0.13 * math.cos(st["yaw"]), st["y"] + 0.13 * math.sin(st["yaw"])),
                    (st["x"], st["y"]), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                                        color=col, lw=0.6, shrinkA=0, shrinkB=0), zorder=4)
        ax.plot(st["x"], st["y"], "o", ms=2.2, color=col, mew=0, zorder=5)

    # signs: one dot per sign, coloured by its case's outcome; failed targets marked
    fails = []
    for c in scored:
        ok = rows[c["case"]]["state"] == "success"
        for s in c["signs"]:
            x, y = s["x"] + 0.05 * math.cos(s["yaw"]), s["y"] + 0.05 * math.sin(s["yaw"])
            if ok:
                ax.plot(x, y, "o", ms=3.0, color=P_OK, mec="white", mew=0.3, alpha=0.85, zorder=5)
            elif s["fruit"] == "banana":
                fails.append((c["case"], x, y, s["yaw"]))
            else:
                ax.plot(x, y, "o", ms=3.0, mfc="white", mec=P_BAD, mew=0.6, zorder=5)
    for k, x, y, yaw in fails:
        ax.plot(x, y, "X", ms=5.5, color=P_BAD, mec="white", mew=0.4, zorder=7)
    # trial numbers of failed targets, in white on the wall behind them (nearby ones together)
    groups = []
    for k, x, y, yaw in sorted(fails, key=lambda f: (f[1], f[2])):
        for g in groups:
            if math.hypot(g["x"] - x, g["y"] - y) < 0.35 and g["yaw"] == yaw:
                g["ks"].append(k)
                g["x"] = (g["x"] + x) / 2
                break
        else:
            groups.append({"ks": [k], "x": x, "y": y, "yaw": yaw})
    for g in groups:
        bx, by = g["x"] - 0.15 * math.cos(g["yaw"]), g["y"] - 0.15 * math.sin(g["yaw"])
        vertical = abs(math.cos(g["yaw"])) > 0.5
        ax.text(bx, by, ", ".join(f"#{k}" for k in sorted(g["ks"])), fontsize=5.5, color="white",
                fontweight="bold", ha="center", va="center", rotation=90 if vertical else 0, zorder=8)

    # 1 m scale bar under the map
    ax.plot([w - 1.0, w], [-0.07, -0.07], color=P_INK, lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(w - 0.5, -0.10, "1 m", fontsize=6, ha="center", va="top")
    ax.set_xlim(-0.02, w + 0.02)
    ax.set_ylim(-0.02, h + 0.02)
    ax.set_aspect("equal")
    ax.axis("off")


def forest_rows(cases, rows):
    scored = [c for c in cases if rows[c["case"]]["state"] in ("success", "failure")]
    ok = {c["case"]: rows[c["case"]]["state"] == "success" for c in scored}

    def group(key):
        out = defaultdict(list)
        for c in scored:
            out[key(c)].append(ok[c["case"]])
        return out

    target = {c["case"]: next(s for s in c["signs"] if s["fruit"] == "banana") for c in scored}
    blocks = [("All trials", {"All trials": list(ok.values())}),
              ("Start", {"Hidden (no sign in view)": group(lambda c: c["start"]["signs_in_sight"] == 0)[True],
                         "One sign in view": group(lambda c: c["start"]["signs_in_sight"] == 0)[False]}),
              ("Target room", {REGION_NAME[r]: v for r, v in sorted(group(lambda c: c["target_region"]).items(),
                                                                       key=lambda kv: list(REGION_NAME).index(kv[0]))}),
              ("Target sign position", dict(sorted(group(lambda c: WALL_KIND[target[c["case"]]["cell"]]).items(),
                                                   key=lambda kv: list(dict.fromkeys(WALL_KIND.values())).index(kv[0]))))]
    return blocks


def paper_forest(ax, cases, rows):
    blocks = forest_rows(cases, rows)
    y, ticks, labels, heads = 0, [], [], []
    for head, groups in blocks:
        if head != "All trials":
            heads.append((y, head))
            y += 1
        for name, vals in groups.items():
            if not vals:
                continue
            k, n = sum(vals), len(vals)
            lo, hi = clopper_pearson(k, n)
            col = P_BAD if k < n else P_OK
            bold = head == "All trials"
            ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=0.9 if bold else 0.7, solid_capstyle="butt")
            ax.plot(100 * k / n, y, "D" if bold else "o", ms=4.2 if bold else 3.2, color=col, mec="white", mew=0.4)
            ax.text(103, y, f"{k}/{n}", fontsize=6.5, va="center", ha="left", fontweight="bold" if bold else None,
                    color=P_INK, clip_on=False)
            ticks.append(y)
            labels.append(name)
            y += 1
        y += 0.4
    for yy, head in heads:
        ax.text(-0.01, yy, head, transform=ax.get_yaxis_transform(), fontsize=6.5, fontweight="bold",
                ha="right", va="center")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=3)
    for t in ax.get_yticklabels():
        if t.get_text() == "All trials":
            t.set_fontweight("bold")
    ax.set_ylim(y - 0.6, -0.8)
    ax.set_xlim(40, 100)
    ax.set_xticks([40, 60, 80, 100])
    ax.set_xlabel("Success rate (%), 95 % exact CI")
    ax.axvline(100, color=P_RULE, lw=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def paper_headings(ax, cases):
    sectors = Counter(c["start"]["sector"] for c in cases)
    theta = np.arange(8) * math.pi / 4
    ax.bar(theta, [sectors[k] for k in range(8)], width=math.pi / 4 * 0.82, color=P_OK, alpha=0.75, lw=0)
    ax.set_xticks(theta)
    ax.set_xticklabels(["E", "", "N", "", "W", "", "S", ""], fontsize=6, color=P_INK2)
    ax.tick_params(axis="x", pad=-1)
    top = max(sectors.values())
    ax.set_yticks([top])
    ax.set_yticklabels([str(top)], fontsize=5.5, color=P_INK2)
    ax.set_rlabel_position(22.5)
    ax.grid(color=P_RULE, lw=0.4)
    ax.spines["polar"].set_linewidth(0.5)


def fig_paper(plt, cases, rows, ctx, path):
    """One-glance figure in a paper's style: (a) every trial on the arena map, coloured by
    outcome; (b) success rate with exact CIs by condition; (c) start headings."""
    from matplotlib.lines import Line2D

    paper_style(plt)
    fig = plt.figure(figsize=(7.16, 4.2))
    ax = fig.add_axes([0.035, 0.115, 0.50, 0.79])
    paper_map(ax, cases, rows, ctx)
    fb = fig.add_axes([0.745, 0.43, 0.20, 0.475])
    paper_forest(fb, cases, rows)
    pc = fig.add_axes([0.635, 0.045, 0.13, 0.18], projection="polar")
    paper_headings(pc, cases)

    scored = [c for c in cases if rows[c["case"]]["state"] in ("success", "failure")]
    k = sum(rows[c["case"]]["state"] == "success" for c in scored)
    hidden = sum(c["start"]["signs_in_sight"] == 0 for c in scored)
    n_regions = len({c["target_region"] for c in scored})
    panel_label(fig, ax, "a", f"{len(scored)} randomised trials: {3 * len(scored)} sign placements, "
                               f"{len(scored)} start poses ({hidden} hidden)", dx=-0.025)
    panel_label(fig, fb, "b", "Success by condition", dx=-0.16)
    fig.text(0.585, 0.275, "c", fontsize=9, fontweight="bold", va="bottom")
    fig.text(0.607, 0.275, "Start headings (trials per 45°)", fontsize=7.5, va="bottom")
    fig.text(0.81, 0.13, f"{k}/{len(scored)} trials completed\n(all three signs confirmed,\n"
                         f"parked in the target room)\n{n_regions} target rooms, 16 wall\npositions, 8 headings",
             fontsize=6.5, va="center", ha="left", color=P_INK2, linespacing=1.35)

    hs = [Line2D([], [], color=P_OK, marker="o", lw=0, ms=3.5, mec="white", mew=0.3, label="Sign, trial succeeded"),
          Line2D([], [], color=P_BAD, marker="o", mfc="white", lw=0, ms=3.5, mew=0.6, label="Sign, trial failed"),
          Line2D([], [], color=P_BAD, marker="X", lw=0, ms=5, mec="white", mew=0.4, label="Target of a failed trial"),
          Line2D([], [], color=P_OK, marker=r"$\rightarrow$", lw=0, ms=7, label="Start pose and heading"),
          Line2D([], [], color=P_START, marker="s", lw=0, ms=6, label="Allowed start area"),
          Line2D([], [], color=P_ROOM, marker="s", lw=0, ms=6, label="Room floor")]
    if k == len(scored):
        hs = [hs[0], hs[3], hs[4], hs[5]]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.025, 0.0), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=1.0, fontsize=6.3)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    plt.rcdefaults()


def fig_markers(plt, cases, rows, ctx, path):
    fig, ax = plt.subplots(figsize=(10, 9.2))
    base(ax, ctx)
    cell_n, cell_ok, cell_xy = Counter(), Counter(), defaultdict(list)
    for c in cases:
        r = rows[c["case"]]
        for s in c["signs"]:
            sign_mark(ax, s, r)
            key = (s["region"], s["cell"])
            if r["state"] in ("success", "failure"):
                cell_n[key] += 1
                cell_ok[key] += r["state"] == "success"
            cell_xy[key].append((s["x"], s["y"], s["yaw"]))
    for key, pts in cell_xy.items():  # on the outer wall behind the signs, along it
        x, y = np.mean([p[:2] for p in pts], axis=0)
        yaw = pts[0][2]
        x, y = x - 0.1 * math.cos(yaw), y - 0.1 * math.sin(yaw)
        vertical = abs(math.cos(yaw)) > 0.5
        sep = "  " if vertical else "\n"
        ax.text(x, y, f"{key[1].replace('_', ' ')}{sep}{cell_ok[key]}/{cell_n[key]}", fontsize=6.5, color="white",
                ha="center", va="center", rotation=90 if vertical else 0, zorder=6)
    ax.set_title(f"Sign positions in {len(cases)} cases ({3 * len(cases)} signs): "
                 "colour = fruit, shape = how it was confirmed; wall text = wall kind, successful / run cases",
                 fontsize=10, color=INK)
    pending = any(rows[c["case"]]["state"] not in ("success", "failure") for c in cases)
    ax.legend(handles=fruit_handles(pending), loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False,
              fontsize=8)
    fig.tight_layout()
    save(fig, path)
    plt.close(fig)


def fig_starts(plt, cases, rows, ctx, path):
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13, 8.5))
    ax = fig.add_axes([0.02, 0.06, 0.62, 0.88])
    base(ax, ctx)
    for c in cases:
        st, r = c["start"], rows[c["case"]]
        colour = {"success": GOOD, "failure": BAD}.get(r["state"], "#aaaaaa")
        ax.annotate("", (st["x"] + 0.16 * math.cos(st["yaw"]), st["y"] + 0.16 * math.sin(st["yaw"])),
                    (st["x"], st["y"]), arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2), zorder=5)
        ax.plot(st["x"], st["y"], "o" if st["signs_in_sight"] == 0 else "s", color=colour, ms=6,
                mfc=colour if r["state"] != "failure" else "white", zorder=6)
    ax.set_title(f"{len(cases)} start poses (arrow = heading)", fontsize=11, color=INK)
    hs = [Line2D([], [], color=GOOD, marker="o", lw=0, label="success"),
          Line2D([], [], color=BAD, marker="o", mfc="white", lw=0, label="failure"),
          Line2D([], [], color=INK, marker="o", lw=0, mfc="none", label="hidden: no sign in sight"),
          Line2D([], [], color=INK, marker="s", lw=0, mfc="none", label="1 sign in sight (no hidden spot exists)")]
    if any(rows[c["case"]]["state"] not in ("success", "failure") for c in cases):
        hs.insert(2, Line2D([], [], color="#aaaaaa", marker="o", lw=0, label="not run yet"))
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=8)

    polar = fig.add_axes([0.70, 0.52, 0.26, 0.38], projection="polar")
    sectors = Counter(c["start"]["sector"] for c in cases)
    theta = np.arange(8) * math.pi / 4
    polar.bar(theta, [sectors[k] for k in range(8)], width=math.pi / 4 * 0.85, color="#257de0", alpha=0.85)
    polar.set_xticks(theta)
    polar.set_xticklabels([f"{k * 45}°" for k in range(8)], fontsize=8, color=INK2)
    polar.tick_params(axis="y", labelsize=7, colors=INK2)
    polar.set_title("start heading (arena frame): cases per 45° sector", fontsize=9, color=INK, pad=14)

    bars = fig.add_axes([0.72, 0.10, 0.24, 0.30])
    zones = Counter(c["start"]["zone"] for c in cases)
    names = sorted(zones)
    bars.barh(names, [zones[z] for z in names], color="#257de0", height=0.6)
    for i, z in enumerate(names):
        bars.text(zones[z] + 0.3, i, str(zones[z]), va="center", fontsize=8, color=INK)
    bars.set_title("cases per start zone", fontsize=9, color=INK)
    bars.tick_params(labelsize=8, colors=INK2)
    for side in ("top", "right"):
        bars.spines[side].set_visible(False)
    bars.set_xlim(0, max(zones.values()) * 1.25)
    save(fig, path)
    plt.close(fig)


def fig_parks(plt, cases, rows, ctx, path):
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10, 9.2))
    base(ax, ctx)
    for c in cases:
        r = rows[c["case"]]
        if "park_x" not in r:
            continue
        t = next(s for s in c["signs"] if s["fruit"] == "banana")
        colour = GOOD if r["park_ok"] else BAD
        ax.plot([r["park_x"], t["x"]], [r["park_y"], t["y"]], color="#999999", lw=0.6, zorder=3)
        ax.plot(t["x"], t["y"], "s", color=FRUIT["banana"], ms=5, zorder=4)
        ax.plot(r["park_x"], r["park_y"], "o" if r["park_ok"] else "x", color=colour, ms=7,
                mfc=colour if r["park_ok"] else None, mew=1.6, zorder=5)
    hs = [Line2D([], [], color=GOOD, marker="o", lw=0, label="parked in the target's region"),
          Line2D([], [], color=BAD, marker="x", lw=0, label="parked elsewhere"),
          Line2D([], [], color=FRUIT["banana"], marker="s", lw=0, label="target sign (banana)"),
          Line2D([], [], color="#999999", lw=0.8, label="parking pose to its target")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False, fontsize=8)
    n = sum("park_x" in rows[c["case"]] for c in cases)
    ax.set_title(f"Parking poses ({n} cases that reached parking)", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, path)
    plt.close(fig)


def fig_cells(plt, cases, rows, path):
    n, ok = Counter(), Counter()
    tn, tok = Counter(), Counter()
    for c in cases:
        r = rows[c["case"]]
        if r["state"] not in ("success", "failure"):
            continue
        for s in c["signs"]:
            key = f"{s['region']} / {s['cell']}"
            n[key] += 1
            ok[key] += r["state"] == "success"
            if s["fruit"] == "banana":
                tn[key] += 1
                tok[key] += r["state"] == "success"
    keys = sorted({f"{s['region']} / {s['cell']}" for c in cases for s in c["signs"]})
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(keys) + 1.4))
    y = np.arange(len(keys))
    ax.barh(y, [n[k] for k in keys], color="#cce3fd", height=0.62, label="cases with a sign here")
    ax.barh(y, [ok[k] for k in keys], color="#257de0", height=0.62, label="of which successful")
    for i, k in enumerate(keys):
        ax.text(n[k] + 0.3, i, f"{ok[k]}/{n[k]}   (as target: {tok[k]}/{tn[k]})", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(keys, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(list(n.values()) + [1]) * 1.45)
    ax.set_xlabel("cases", color=INK2)
    ax.tick_params(axis="x", colors=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Cases and successes per region / kind of wall", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, path)
    plt.close(fig)


def fig_times(plt, cases, rows, path):
    regions = sorted({c["target_region"] for c in cases})
    fig, ax = plt.subplots(figsize=(9, 4.6))
    rng = np.random.default_rng(0)
    for i, reg in enumerate(regions):
        pts = [(rows[c["case"]].get("total_s") or rows[c["case"]].get("blind_wall_s"), rows[c["case"]]["state"])
               for c in cases if c["target_region"] == reg and rows[c["case"]]["state"] in ("success", "failure")]
        for t, state in pts:
            if t is None:
                continue
            ax.plot(i + rng.uniform(-0.15, 0.15), t, "o" if state == "success" else "x",
                    color=GOOD if state == "success" else BAD, ms=7, mfc="white" if state == "success" else None,
                    mew=1.5)
        good = [t for t, s in pts if s == "success" and t is not None]
        if good:
            med = statistics.median(good)
            ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2)
            ax.text(i + 0.33, med, f"{med:.0f} s", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(regions)))
    ax.set_xticklabels([r.replace("_", " ") for r in regions], fontsize=9, color=INK)
    ax.set_ylabel("search + parking time (s, SIM)", color=INK2)
    ax.grid(axis="y", lw=0.4, color="#dddddd")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Time per case by the target's region (bar = median of successes; x = failure)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, path)
    plt.close(fig)


def fig_overview(plt, cases, rows, ctx, path):
    cols = 10
    nrows = math.ceil(len(cases) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(2.1 * cols, 2.2 * nrows + 0.6), squeeze=False)
    for ax in axes.flat[len(cases):]:
        ax.axis("off")
    for ax, c in zip(axes.flat, cases):
        r = rows[c["case"]]
        base(ax, ctx, labels=False)
        for s in c["signs"]:
            sign_mark(ax, s, r, ms=5)
        st = c["start"]
        ax.annotate("", (st["x"] + 0.3 * math.cos(st["yaw"]), st["y"] + 0.3 * math.sin(st["yaw"])),
                    (st["x"], st["y"]), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0), zorder=6)
        if "park_x" in r:
            ax.plot(r["park_x"], r["park_y"], "*", color=GOOD if r["park_ok"] else BAD, ms=9, zorder=7)
        mark = {"success": "✓", "failure": "✗", "infra": "infra", "not run": "–"}[r["state"]]
        ax.set_title(f"case {c['case']} {mark}", fontsize=8,
                     color={"success": GOOD, "failure": BAD}.get(r["state"], INK2))
    fig.suptitle("All cases: signs (colour = fruit, shape = how confirmed), start (arrow), parking (star)",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, path, dpi=110)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design", type=Path, default=DESIGN)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=None, help="default: <runs>/../report (pilot: <runs>_report)")
    parser.add_argument("--max-error-m", type=float, default=0.3)
    parser.add_argument("--compare", type=Path, default=None,
                        help="an earlier runs folder of the same design: results_compare puts it on the left")
    args = parser.parse_args(argv)
    out = args.out or (args.runs.parent / ("report" if args.runs.name == "runs" else f"{args.runs.name}_report"))
    out.mkdir(parents=True, exist_ok=True)

    design = json.loads((args.design / "design.json").read_text())
    done = {int(p.name[5:]) for p in args.runs.glob("case_*") if (p / "outcome.json").exists()}
    cases = [c for c in design["cases"] if args.runs.name == "runs" or c["case"] in done]
    rows = {c["case"]: score(c, args.runs / f"case_{c['case']:02d}", args.max_error_m) for c in cases}

    fields = []
    for r in rows.values():
        fields += [k for k in r if k not in fields]
    with open(out / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows.values())

    scored = [r for r in rows.values() if r["state"] in ("success", "failure")]
    k, n = sum(r["state"] == "success" for r in scored), len(scored)
    lo, hi = clopper_pearson(k, n)
    times = [r["total_s"] for r in scored if r["state"] == "success" and r.get("total_s")]
    kinds = Counter(r.get(f"{f}_kind") for r in scored for f in FRUIT)
    lines = [f"# Blind search, randomised SIM trials ({len(cases)} cases in the design)", "",
             f"- scored cases: {n}; successful: {k}" + (f" ({100 * k / n:.1f} %, 95 % CI {100 * lo:.1f}-{100 * hi:.1f} %)" if n else ""),
             f"- not run: {sum(r['state'] == 'not run' for r in rows.values())}; infrastructure failures after retries: "
             f"{sum(r['state'] == 'infra' for r in rows.values())}; cases that needed a retry: "
             f"{sum((r.get('retries') or 0) > 0 for r in rows.values())}",
             f"- hidden starts (no sign in sight): {sum(r['signs_in_sight'] == 0 for r in scored)}; one sign in sight: "
             f"{sum(r['signs_in_sight'] == 1 for r in scored)}"]
    if times:
        q = np.percentile(times, [25, 50, 75])
        lines.append(f"- time of successful cases (search + parking, SIM): median {q[1]:.0f} s, "
                     f"IQR {q[0]:.0f}-{q[2]:.0f} s, max {max(times):.0f} s")
    lines += [f"- signs confirmed at a door: {kinds['door']}, head-on (REVISIT): {kinds['look']}, missed: {kinds['missed']}",
              f"- cases that used the safety net: {sum((r.get('net_stops') or 0) > 0 for r in scored)}; "
              f"with a REVISIT: {sum((r.get('revisits') or 0) > 0 for r in scored)}",
              f"- sign position error (confirmed signs): max "
              f"{max([r[f'{f}_err_m'] for r in scored for f in FRUIT if f'{f}_err_m' in r] or [0]):.2f} m"]
    fails = [r for r in rows.values() if r["state"] in ("failure", "infra")]
    if fails:
        lines += ["", "## Failures", ""] + [f"- case {r['case']} ({r['state']}): {r.get('notes') or r.get('error')}"
                                           for r in fails]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    geometry, task, radius = rm.load("real")
    ctx = (geometry, task, rm.reachable_floor(geometry, [float(v) for v in task["start"]["pose_arena"]], radius), [])
    plt.rcParams["pdf.fonttype"] = 42
    fig_paper(plt, cases, rows, ctx, out / "paper_trials")
    fig_coverage(plt, cases, rows, ctx, out / "coverage")
    fig_results(plt, [("Results", cases, rows)], ctx, out / "results")
    if args.compare:
        old = {c["case"]: score(c, args.compare / f"case_{c['case']:02d}", args.max_error_m) for c in cases}

        def label(runs, fallback):
            v = runs.parent / "code_version.txt"
            return f"{fallback} (code {v.read_text().strip()})" if v.exists() else fallback

        fig_results(plt, [(label(args.compare, "Before"), cases, old), (label(args.runs, "After"), cases, rows)],
                    ctx, out / "results_compare")
    fig_markers(plt, cases, rows, ctx, out / "markers.png")
    fig_starts(plt, cases, rows, ctx, out / "starts.png")
    fig_parks(plt, cases, rows, ctx, out / "parks.png")
    fig_cells(plt, cases, rows, out / "cells.png")
    fig_times(plt, cases, rows, out / "times.png")
    fig_overview(plt, cases, rows, ctx, out / "overview.png")
    print("\n".join(lines))
    print(f"report in {out}")


if __name__ == "__main__":
    main()
