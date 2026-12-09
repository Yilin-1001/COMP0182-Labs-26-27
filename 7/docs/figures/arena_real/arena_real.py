"""Top-down diagram of the real-size SIM arena (ARENA=real).

Drawn from config/static/arena_real.json, config/static/sim_task_real.yaml and
maps/arena_real.pgm. Run from the lab folder:

    python3 docs/figures/arena_real/arena_real.py
"""

import json
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402
import yaml  # noqa: E402

LAB = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_suffix(".png")
geometry = json.loads((LAB / "config/static/arena_real.json").read_text())
task = yaml.safe_load((LAB / "config/static/sim_task_real.yaml").read_text())
meta = yaml.safe_load((LAB / "maps/arena_real.yaml").read_text())
W, H = geometry["arena_size_m"]
CX = W / 2

WALL, L_RETURN, INK, MUTED = "#4a4f55", "#b5651d", "#1f2328", "#6e7781"
FRUIT = {"banana": "#d4a20a", "apple": "#c0392b", "strawberry": "#d6336c"}

fig, ax = plt.subplots(figsize=(9.2, 9.0), dpi=150)

# the occupancy map the robot loads, faint, to show the rasterised walls
image = cv2.imread(str(LAB / "maps" / meta["image"]), cv2.IMREAD_GRAYSCALE)
res, (ox, oy, _) = meta["resolution"], meta["origin"]
h, w = image.shape
shade = (image == 0) * 0.16
ax.imshow(shade, cmap="Greys", vmin=0, vmax=1, origin="upper", interpolation="nearest",
          extent=(ox, ox + w * res, oy, oy + h * res), zorder=0)

# walls as built in Gazebo: one box per 0.50 x 0.17 m brick, joints in white
for wall in geometry["walls"]:
    x0, y0, x1, y1 = wall["bounds_m"]
    colour = L_RETURN if wall["name"] == "left_front_return" else WALL
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=colour, edgecolor="white", lw=0.7, zorder=2))


def label(x, y, text, size=10, weight="bold", colour=INK):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight=weight, color=colour, zorder=5)


# rooms and areas
label(0.67, 2.40, "B1", 13); label(CX, 2.40, "B2", 13); label(2.51, 2.40, "B3", 13)
label(0.67, 0.42, "front-left", 9, "normal"); label(CX, 0.42, "front-\nmiddle", 9, "normal")
label(2.51, 0.42, "front-right", 9, "normal")
label(CX, 1.22, "corridor", 9, "normal", MUTED)
label(0.335, 1.33, "left\nbay\n0.33 m", 7.5, "normal", MUTED)
ax.annotate("near-left L return\n(one-sided, as laid)", xy=(0.5, 1.15), xytext=(-0.5, 1.15),
            fontsize=7.5, color=L_RETURN, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=L_RETURN, lw=0.8), zorder=5)


def gap(x0, x1, y, text, above=True):
    """A doorway width: a double arrow across the opening."""
    ax.annotate("", xy=(x0, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="<->", color="#0b6bcb", lw=1.0, shrinkA=0, shrinkB=0), zorder=6)
    ax.text((x0 + x1) / 2, y + (0.045 if above else -0.045), text, ha="center",
            va="bottom" if above else "top", fontsize=7.5, color="#0b6bcb", zorder=6)


# rear doorways at the dividers' ends (y 2.00), front-room openings at the front dividers' ends (y 1.00)
gap(0.67, 1.17, 1.94, "0.50 m", above=False)
gap(1.34, 1.84, 1.94, "0.50 m", above=False)
gap(2.01, 2.51, 1.94, "0.50 m", above=False)
gap(0.67, 1.17, 0.95, "0.50 m")
gap(2.01, 2.51, 0.95, "0.50 m")
gap(1.34, 1.84, 0.80, "0.50 m")
walls = {wall["name"]: wall["bounds_m"] for wall in geometry["walls"]}


def rise(x, y0, y1, left=False):
    """A vertical clear height between two bricks."""
    ax.annotate("", xy=(x, y0), xytext=(x, y1),
                arrowprops=dict(arrowstyle="<->", color="#0b6bcb", lw=1.0, shrinkA=0, shrinkB=0), zorder=6)
    ax.text(x + (-0.035 if left else 0.035), (y0 + y1) / 2, f"{y1 - y0:.2f} m", fontsize=7.5, color="#0b6bcb",
            va="center", ha="right" if left else "left", zorder=6)


rise(0.585, walls["left_front_return"][3], walls["left_rear_protrusion"][1])
rise(2.76, walls["right_front_protrusion"][3], walls["right_rear_protrusion"][1], left=True)

# signs: id and fruit, facing into the room
key = task["marker_id_to_fruit"]
board = task["markers"]["board_size_m"]
for station, spec in task["markers"]["placements"].items():
    x, y, _ = spec["position_arena_m"]
    fruit = key[spec["id"]]
    ax.add_patch(Rectangle((x - board / 2, y - 0.025), board, 0.05, facecolor=FRUIT[fruit],
                           edgecolor="white", lw=0.6, zorder=7))
    ax.text(x, y - 0.09, f"id {spec['id']} · {fruit}", ha="center", va="top", fontsize=7.5,
            color=FRUIT[fruit], fontweight="bold", zorder=7)

# start A
sx, sy, syaw = task["start"]["pose_arena"]
ax.add_patch(FancyArrow(sx, sy, 0.16 * math.cos(syaw), 0.16 * math.sin(syaw), width=0.025,
                        head_width=0.08, head_length=0.06, length_includes_head=True,
                        color="#1a7f37", zorder=8))
ax.plot(sx, sy, "o", color="#1a7f37", ms=5, zorder=8)
ax.text(sx + 0.06, sy - 0.07, "start A", fontsize=8, color="#1a7f37", fontweight="bold", zorder=8)

# outer dimensions
ax.annotate("", xy=(0, -0.2), xytext=(W, -0.2),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
ax.text(CX, -0.23, f"{W:.2f} m", ha="center", va="top", fontsize=9, color=INK)
ax.annotate("", xy=(W + 0.2, 0), xytext=(W + 0.2, H),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
ax.text(W + 0.23, H / 2, f"{H:.2f} m", ha="left", va="center", fontsize=9, color=INK, rotation=90)

ax.set_xlim(-1.0, W + 0.45)
ax.set_ylim(-0.42, H + 0.32)
ax.set_aspect("equal")
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ax.tick_params(labelsize=8, colors=MUTED)
for side in ax.spines.values():
    side.set_visible(False)
ax.grid(True, lw=0.4, color="#d0d7de", zorder=-1)
ax.set_xlabel("x right, y towards the rear rooms (m); arena = map = world frame", fontsize=8, color=MUTED)
ax.set_title(f"Real-size SIM arena (ARENA=real): {W:.2f} × {H:.2f} m, {len(geometry['walls'])} bricks 0.50 × 0.17 m, "
             f"{geometry['wall_height_m']:.2f} m high", fontsize=10, color=INK, loc="left")
fig.text(0.125, 0.035, "Dark grey: Gazebo walls. Faint grey cells: maps/arena_real.pgm (5 cm, grid centred on "
         "x = 1.59). Blue: clear widths. Bricks as in the arena's brick layout drawing.",
         fontsize=7, color=MUTED)
fig.savefig(OUT, bbox_inches="tight")
print(f"wrote {OUT.relative_to(LAB)}")
