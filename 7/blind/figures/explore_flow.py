"""Explore-phase flowchart for the report.

    python3 blind/figures/explore_flow.py   ->  explore_flow.{pdf,svg,png} next to this file
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})

STYLE = {  # fill, edge
    "action": ("#E8F0FA", "#3B6EA5"),
    "decide": ("#FFF6E0", "#B8860B"),
    "good":   ("#E6F4EA", "#2E7D32"),
    "bad":    ("#FDECEA", "#C62828"),
}
LINE = "#4D4D4D"
BW, BH = 3.0, 0.8       # box size (axis units)
DW, DH = 2.75, 1.4      # diamond size

fig, ax = plt.subplots(figsize=(7.4, 8.4))
ax.set_aspect("equal")
ax.axis("off")
nodes = {}


def box(name, x, y, text, kind="action", w=BW, h=BH):
    fill, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                                fc=fill, ec=edge, lw=1.3, zorder=3))
    title, *detail = text.split("\n")
    if not detail:
        ax.text(x, y, title, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
    else:  # bold title over a smaller detail block, centred as a whole
        top = y + (0.30 + 0.22 * len(detail)) / 2
        ax.text(x, top - 0.13, title, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
        ax.text(x, top - 0.30 - 0.11 * len(detail), "\n".join(detail), ha="center", va="center",
                fontsize=8, color="#333333", zorder=4, linespacing=1.2)
    nodes[name] = (x, y, w / 2, h / 2)


def diamond(name, x, y, text, w=DW, h=DH):
    fill, edge = STYLE["decide"]
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                         closed=True, fc=fill, ec=edge, lw=1.3, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, zorder=4, linespacing=1.15)
    nodes[name] = (x, y, w / 2, h / 2)


def port(name, side):
    x, y, hw, hh = nodes[name]
    return {"n": (x, y + hh), "s": (x, y - hh), "e": (x + hw, y), "w": (x - hw, y)}[side]


def path(points, label=None, at=0, offset=(0.12, -0.02), ha="left", arrow=True, dashed=False):
    """Polyline through points; arrow head on the last segment; label near segment `at`."""
    xs, ys = zip(*points)
    ls = (0, (4, 3)) if dashed else "-"
    ax.plot(xs[:-1] + (xs[-1],), ys, color=LINE, lw=1.2, ls=ls, zorder=2, solid_capstyle="butt")
    if arrow:
        ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                                    color=LINE, lw=1.2, shrinkA=0, shrinkB=0))
    if label:
        (x0, y0), (x1, y1) = points[at], points[at + 1]
        ax.text((x0 + x1) / 2 + offset[0], (y0 + y1) / 2 + offset[1], label, fontsize=9,
                ha=ha, va="center", color="#222222", style="italic", zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.6))


# ---- layout -----------------------------------------------------------------
X0, XL, XR = 0.0, -3.6, 3.6      # main, left and right columns
BUS_L, BUS_R = -5.45, 5.6         # loop-back bus (left) and exit bus (right)
Y = dict(start=0.0, spin=-1.05, loop=-1.95, done=-3.0, pend=-4.65, room=-6.3,
         look=-7.75, nav=-9.0, fail=-10.45, end=-12.0)

box("start", X0, Y["start"], "Start", "good", w=1.4, h=0.55)
box("spin", X0, Y["spin"], "Initial spin\n360° in place, first map")
ax.add_patch(plt.Circle((X0, Y["loop"]), 0.09, color=LINE, zorder=3))
nodes["loop"] = (X0, Y["loop"], 0.09, 0.09)
diamond("done", X0, Y["done"], "3 entrances\nconfirmed or\ntimeout?")
diamond("pend", X0, Y["pend"], "Sign sighted\nbut not\nconfirmed?")
box("confirm", XL, Y["pend"], "Confirm entrance\ndrive to entrance view,\nre-read sign, store pose", h=1.05)
diamond("room", X0, Y["room"], "Room not yet\nlooked into?")
diamond("wall", XR, Y["room"], "Unseen wall\nleft?")
box("look", X0, Y["look"], "Room look\nstop outside its door")
box("net", XR, Y["look"], "Safety net\nbest view of unseen walls")
box("nav", X0, Y["nav"], "Navigate\ncamera watches for signs")
diamond("fail", X0, Y["fail"], "6 failures\nin a row?", h=1.1)
diamond("all", XR, Y["fail"], "All 3\nentrances\nconfirmed?")
box("park", XR - 1.1, Y["end"], "Park phase", "good", w=2.0, h=0.55)
box("abort", XR + 1.2, Y["end"], "Mission failed", "bad", w=2.3, h=0.55)

# ---- main path --------------------------------------------------------------
path([port("start", "s"), port("spin", "n")])
path([port("spin", "s"), port("loop", "n")], arrow=False)
path([port("loop", "s"), port("done", "n")])
path([port("done", "s"), port("pend", "n")], "no")
path([port("pend", "s"), port("room", "n")], "no")
path([port("room", "s"), port("look", "n")], "yes")
path([port("look", "s"), port("nav", "n")])
path([port("nav", "s"), port("fail", "n")], "failed: blacklist point")

path([port("pend", "w"), port("confirm", "e")], "yes", offset=(0, 0.17), ha="center")
path([port("room", "e"), port("wall", "w")], "no", offset=(0, 0.17), ha="center")
path([port("wall", "s"), port("net", "n")], "yes")
xn, yn = port("net", "s")
path([(xn, yn), (xn, Y["nav"]), port("nav", "e")])

# ---- loop back (left) -------------------------------------------------------
xc, yc = port("confirm", "n")
loop_w = port("loop", "w")
path([(xc, yc), (xc, Y["loop"])], arrow=False)
path([port("nav", "w"), (BUS_L, Y["nav"]), (BUS_L, Y["loop"])],
     "arrived (room looked into)\nor new sign sighted", at=0, offset=(0, 0.36), ha="center", arrow=False)
path([port("fail", "w"), (BUS_L, Y["fail"]), (BUS_L, Y["nav"])], "no", at=0,
     offset=(0, 0.17), ha="center", arrow=False)
path([(BUS_L, Y["loop"]), loop_w])
ax.text(BUS_L - 0.12, (Y["loop"] + Y["nav"]) / 2, "next round", rotation=90, ha="right",
        va="center", fontsize=9, color="#555555", style="italic")

# ---- leaving the loop (right) -----------------------------------------------
path([port("done", "e"), (BUS_R, Y["done"]), (BUS_R, Y["fail"])], "yes", at=0,
     offset=(0, 0.17), ha="center", arrow=False)
path([port("wall", "e"), (BUS_R, Y["room"])], "no", offset=(0, 0.17), ha="center", arrow=False)
path([(BUS_R, Y["fail"]), port("all", "e")])
path([port("fail", "e"), port("all", "w")], "yes", offset=(0, 0.17), ha="center")
xa, ya = port("all", "s")
path([(xa, ya), (xa, ya - 0.3), (nodes["park"][0], ya - 0.3), port("park", "n")], "yes",
     at=1, offset=(-0.1, 0.15), ha="right")
path([(xa, ya - 0.3), (nodes["abort"][0], ya - 0.3), port("abort", "n")], "no",
     at=0, offset=(0.1, 0.15), ha="left")
ax.text(BUS_R + 0.12, (Y["done"] + Y["fail"]) / 2, "exit loop", rotation=-90, ha="left",
        va="center", fontsize=9, color="#555555", style="italic")

ax.set_xlim(BUS_L - 0.6, BUS_R + 0.6)
ax.set_ylim(Y["end"] - 0.5, Y["start"] + 0.45)
out = Path(__file__).with_suffix("")
for ext in ("pdf", "svg", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", pad_inches=0.05, dpi=300)
print(f"wrote {out}.pdf/.svg/.png")
