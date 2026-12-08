#!/usr/bin/env python3
"""Draw the top-down figures of docs/search_flow/README.md.

Every region, candidate, ray, door line and pose is computed by the real code
in blind/ (scene.py builds the map and replays one search offline). Run from Lab 7:

    python3 docs/search_flow/make_figures.py            # all figures
    python3 docs/search_flow/make_figures.py 3 4        # only figures 3 and 4

Writes images/figN_*.png next to this script. Needs numpy, OpenCV, matplotlib,
PyYAML; fontTools (optional) picks the simplified-Chinese face of Noto Sans CJK.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Polygon, Rectangle
import numpy as np

import scene
from scene import RES, ROOM, SETTINGS, SIGNS, START, TRUTH, TRUTH_COST, H, W
from coverage import CameraCoverage, next_room_look, room_box_mask, room_regions, sign_rooms, split_free
from grid import cast_rays, incidence_cos
from room_geometry import park_pose, room_box, room_profile, view_pose

OUT = Path(__file__).resolve().parent / "images"

# ---------------------------------------------------------------- palette
INK, MUTED, FAINT = "#1F2933", "#6B7280", "#A3A9B3"
WALL, WALL_GHOST = "#555D69", "#B9BEC6"
FLOOR, UNKNOWN = "#F7F8FA", "#E3DDF0"
CORE, BAND = "#CADCF2", "#E8EFF8"
ROOMC, POCKET = "#F5D7A1", "#FBEBD2"
DONE, DONE_EDGE = "#F2D9D6", "#B4413C"
SEEN, UNSEEN = "#2E9E6B", "#E07B39"
CAM, SIGN_C, VIOLET = "#0E9384", "#111111", "#7C3AED"
ROBOT = "#1E3A5F"
DOOR = "#047857"
STEP = {"room": "#2563EB", "safety": "#D97706", "confirm": "#059669", "park": "#DC2626"}


def use_chinese_font():
    """Noto Sans CJK SC from the system .ttc (matplotlib 3.5 would read only its JP face)."""
    try:
        from fontTools.ttLib import TTCollection
    except ImportError:
        TTCollection = None
    cache = Path(tempfile.gettempdir()) / "search_flow_fonts"
    cache.mkdir(exist_ok=True)
    for weight in ("Regular", "Bold"):
        src = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
        target = cache / f"NotoSansCJKsc-{weight}.otf"
        if TTCollection and not target.exists() and src.exists():
            for font in TTCollection(str(src)).fonts:
                if font["name"].getDebugName(1) == "Noto Sans CJK SC":
                    font.save(str(target))
                    break
        if target.exists():
            font_manager.fontManager.addfont(str(target))
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]


use_chinese_font()
plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "font.size": 10})

EXTENT = (TRUTH.origin_x, TRUTH.origin_x + TRUTH.width * RES,
          TRUTH.origin_y, TRUTH.origin_y + TRUTH.height * RES)
FULL = ((-0.08, W + 0.08), (-0.08, H + 0.08))


# ---------------------------------------------------------------- drawing helpers
def rgba(color, alpha=1.0):
    c = matplotlib.colors.to_rgba(color)
    return (c[0], c[1], c[2], alpha)


def layer(ax, mask, color, alpha=1.0, z=1):
    """Paint the grid cells of a boolean mask (crisp, axis-aligned)."""
    img = np.zeros(mask.shape + (4,))
    img[mask] = rgba(color, alpha)
    ax.imshow(img, origin="lower", extent=EXTENT, interpolation="nearest", zorder=z)


def smooth(ax, mask, color, alpha=1.0, z=1, edge=None, lw=1.0):
    """Paint a region with smooth outlines (walls drawn on top hide its wall-side edge)."""
    up = 6
    m = cv2.resize(mask.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    m = cv2.GaussianBlur(m, (0, 0), up * 0.7)
    xs = np.linspace(EXTENT[0], EXTENT[1], m.shape[1])
    ys = np.linspace(EXTENT[2], EXTENT[3], m.shape[0])
    if m.max() > 0.5:
        ax.contourf(xs, ys, m, levels=[0.5, 2], colors=[color], alpha=alpha, zorder=z)
        if edge:
            ax.contour(xs, ys, m, levels=[0.5], colors=[edge], linewidths=lw, zorder=z + 0.1)


def arena(ax, grid=None, lim=FULL, mode="solid"):
    """Floor, walls and (for a live map) unknown floor.

    mode "solid": every wall drawn as it is (the map's walls are the arena's walls);
    mode "states": walls the LiDAR has not hit yet are drawn as faint ghosts.
    """
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    inside = TRUTH.data >= 0
    layer(ax, inside & ~TRUTH.occupied, FLOOR, z=0.1)
    if grid is not None:
        layer(ax, grid.unknown & inside & ~TRUTH.occupied, UNKNOWN, z=0.5)
    if grid is not None and mode == "states":
        ghost = TRUTH.occupied & ~grid.occupied
        layer(ax, ghost, "#FFFFFF", z=5)
        xs = EXTENT[0] + (np.arange(TRUTH.width) + 0.5) * RES
        ys = EXTENT[2] + (np.arange(TRUTH.height) + 0.5) * RES
        ax.contour(xs, ys, TRUTH.occupied.astype(float), levels=[0.5], colors=[WALL_GHOST], linewidths=0.9,
                   zorder=5.05)
        layer(ax, grid.occupied, WALL, z=5.1)
    else:
        layer(ax, TRUTH.occupied, WALL, z=5)


def title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24 if sub else 8)
    if sub:
        ax.text(0.0, 1.012, sub, transform=ax.transAxes, fontsize=9.2, color=MUTED, va="bottom")


def robot(ax, pose, color=ROBOT, r=0.11, z=12, hollow=False, arrow=0.30):
    x, y, yaw = pose
    ax.add_patch(Circle((x, y), r, facecolor="white" if hollow else color,
                        edgecolor=color if hollow else "white", lw=1.6 if hollow else 1.2, zorder=z))
    if arrow:
        ax.add_patch(FancyArrowPatch((x + r * math.cos(yaw), y + r * math.sin(yaw)),
                                     (x + (r + arrow) * math.cos(yaw), y + (r + arrow) * math.sin(yaw)),
                                     arrowstyle="-|>,head_length=4.5,head_width=2.8", color=color,
                                     lw=1.6, zorder=z + 0.5, shrinkA=0, shrinkB=0))


def sign(ax, s, text=True, z=14, fs=8.5, alpha=1.0):
    x, y = s.xy
    ax.add_patch(Rectangle((x - 0.12, y - 0.04), 0.24, 0.08, facecolor=SIGN_C, edgecolor="white",
                           lw=0.8, zorder=z, alpha=alpha))
    if text:
        ax.text(x, y - 0.12, s.label, ha="center", va="top", fontsize=fs, color=SIGN_C, zorder=z,
                fontweight="bold", alpha=alpha,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85 * alpha))


def fov(ax, grid, pose, half, color=CAM, alpha=0.18, edge=True, z=8, max_range=3.0, ls="-"):
    x, y, yaw = pose
    angles = yaw + np.linspace(-half, half, 81)
    dist, *_ = cast_rays(grid, x, y, angles, max_range)
    pts = np.column_stack([np.r_[x, x + np.cos(angles) * dist, x], np.r_[y, y + np.sin(angles) * dist, y]])
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, alpha=alpha, edgecolor="none", zorder=z))
    if edge:
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.0, ls=ls, zorder=z + 0.1)


def callout(ax, xy, text, xytext, color=INK, fs=8.8, z=20, arrow=True):
    ax.annotate(text, xy=xy, xytext=xytext, ha="center", va="center", fontsize=fs, color=color, zorder=z,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=rgba(color, 0.5), lw=0.8),
                arrowprops=dict(arrowstyle="-", color=rgba(color, 0.8), lw=0.9, shrinkA=0, shrinkB=3)
                if arrow else None)


def scalebar(ax):
    """1 m bar just below the panel's lower-left corner."""
    x0, y0 = ax.get_xlim()[0] + 0.05, ax.get_ylim()[0] - 0.14
    ax.plot([x0, x0 + 1.0], [y0, y0], color=INK, lw=2.2, solid_capstyle="butt", clip_on=False)
    ax.text(x0 + 1.08, y0, "1 m", va="center", fontsize=8.5, color=MUTED, clip_on=False)


def legend_below(fig, axes, handles, ncol, gap=0.07):
    fig.canvas.draw()
    y0 = min(ax.get_position().y0 for ax in np.atleast_1d(axes))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y0 - gap), ncol=ncol,
               frameon=False, fontsize=9.2, handlelength=1.6, columnspacing=1.8)


def patch(color, label, edge=None, alpha=1.0, ls="-"):
    return Patch(facecolor=rgba(color, alpha), edgecolor=edge or "none", label=label, linestyle=ls)


def dot(color, label, ms=6, marker="o", hollow=False):
    return Line2D([], [], marker=marker, ls="none", color=color, markersize=ms, label=label,
                  markerfacecolor="white" if hollow else color)


def line(color, label, ls="-", lw=2.2):
    return Line2D([], [], color=color, ls=ls, lw=lw, label=label)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def draw_box(ax, b, z=2, alpha=0.85):
    perp = np.array([-b.facing[1], b.facing[0]])
    corners = np.array([b.marker + t * b.facing + l * perp
                        for t, l in ((0, b.left), (b.depth, b.left), (b.depth, -b.right), (0, -b.right))])
    ax.add_patch(Polygon(corners, closed=True, facecolor=rgba(DONE, alpha), edgecolor=DONE_EDGE, lw=1.3,
                         ls=(0, (4, 2)), zorder=z))


def travel(ax, a, b):
    ax.annotate("", xy=b, xytext=a, zorder=9,
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, ls=(0, (3, 2)), shrinkA=9, shrinkB=10))


_REPLAY = None


def run():
    global _REPLAY
    if _REPLAY is None:
        _REPLAY = scene.replay()
    return _REPLAY


def target_sign():
    return next(s for s in SIGNS.values() if s.fruit == scene.TARGET)


def kind_color(kind):
    if kind == "room":
        return STEP["room"]
    if kind == "confirm":
        return STEP["confirm"]
    if kind in ("return", "park"):
        return STEP["park"]
    return STEP["safety"]


# ---------------------------------------------------------------- figure 0: one whole run
def fig0_overview():
    r = run()
    fig, ax = plt.subplots(figsize=(8.4, 8.4))
    arena(ax)
    for s in r.stops:
        c = kind_color(s.kind)
        pts = np.array(s.path + [s.reached[:2]])
        ax.plot(pts[:, 0], pts[:, 1], color=c, lw=2.4, alpha=0.9, solid_capstyle="round",
                solid_joinstyle="round", zorder=6)
        if s.interrupted_by is not None:
            gx, gy = s.goal[:2]
            ax.plot([s.reached[0], gx], [s.reached[1], gy], color=c, lw=1.4, ls=(0, (2, 2)), zorder=6)
            ax.scatter([gx], [gy], s=30, facecolor="white", edgecolor=c, lw=1.4, zorder=7)
            ax.text(s.reached[0] + 0.16, s.reached[1] - 0.02, "!", color=VIOLET, fontsize=15,
                    fontweight="bold", zorder=15, va="center")
    groups = []   # stops at the same place share one label
    for i, s in enumerate(r.stops, 1):
        for g in groups:
            if math.hypot(g["xy"][0] - s.reached[0], g["xy"][1] - s.reached[1]) < 0.25 and g["kind"] == s.kind:
                g["n"].append(i)
                break
        else:
            groups.append({"xy": s.reached[:2], "n": [i], "kind": s.kind})
    for g in groups:
        c = kind_color(g["kind"])
        label = "·".join(str(n) for n in g["n"])
        ax.text(g["xy"][0], g["xy"][1], label, ha="center", va="center", fontsize=8.4, color="white",
                fontweight="bold", zorder=16,
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.45", fc=c, ec="white", lw=1.0))
    park = r.stops[-1].reached
    ax.text(park[0] + 0.25, park[1], "停车", fontsize=9.5, color=STEP["park"], fontweight="bold",
            va="center", zorder=16)
    robot(ax, START, z=17)
    ax.add_patch(Circle(START[:2], 0.34, facecolor="none", edgecolor=ROBOT, lw=1.0, ls=(0, (3, 2)), zorder=7))
    ax.text(START[0] + 0.42, START[1] - 0.05, "起点 A\n先原地转一圈", fontsize=8.8, color=ROBOT, zorder=17,
            va="center")
    for s in SIGNS.values():
        sign(ax, s)
    scalebar(ax)
    title(ax, "一次完整运行（离线回放）",
          "编号 = 停靠顺序；颜色 = 这一站由哪一步决定；“!” = 赶路途中看见新牌子，立即停下")
    legend_below(fig, ax, [line(STEP["room"], "③-1 Room look"), line(STEP["safety"], "③-2 Safety net"),
                           line(STEP["confirm"], "④ 确认门口 view pose"),
                           line(STEP["park"], "⑤ 回到目标门口并停车"),
                           Line2D([], [], color=MUTED, ls=(0, (2, 2)), lw=1.4, marker="o",
                                  markerfacecolor="white", label="被打断而放弃的目标")], ncol=3)
    save(fig, "fig0_overview")


# ---------------------------------------------------------------- figure 1: grid partition
def fig1_grid():
    r = run()
    s = SETTINGS
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4))
    plt.subplots_adjust(wspace=0.07)

    # (a) the three cell states on the live map after the start spin
    ax = axes[0]
    grid, *_ = r.snapshots["after_spin"]
    arena(ax, grid, mode="states")
    robot(ax, START)
    callout(ax, (5.3, 5.0), "unknown（-1）\nLiDAR 还没扫到", (4.75, 4.45), color="#6D5BA6")
    callout(ax, (3.65, 2.5), "free（0–25）\n可通行", (4.6, 2.35))
    callout(ax, (2.62, 4.6), "occupied（≥ 65）\nLiDAR 打到的墙表皮", (1.25, 3.45), color=INK)
    callout(ax, (0.35, 1.0), "灰色细线 = 还没被扫到的墙\n（地图里没有，仅作参照）", (1.4, 1.05), color=MUTED, fs=8.3)
    title(ax, "(a) 实时 /map：每个格子三种状态", "起步原地转一圈之后的地图（分辨率 0.05 m）")
    scalebar(ax)

    # (b) split_free on the full map
    ax = axes[1]
    arena(ax)
    core, pockets = split_free(TRUTH, s.pocket_opening_radius, s.pocket_min_area)
    rr = int(round(s.pocket_opening_radius / RES))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
    band = (cv2.dilate(core.astype(np.uint8), disk) > 0) & TRUTH.free & ~core
    labels, rooms, _ = room_regions(TRUTH, s)
    small = pockets & (labels == 0)
    smooth(ax, band, BAND, z=1)
    smooth(ax, core, CORE, z=1.5, edge="#5B8BD0", lw=0.9)
    smooth(ax, labels > 0, ROOMC, z=1.5)
    smooth(ax, small, POCKET, z=1.5)
    for (cx, cy), _area in rooms.values():
        ax.scatter([cx], [cy], marker="x", s=30, color="#9A5B13", lw=1.4, zorder=8)
    d = s.pocket_opening_radius
    ax.add_patch(Circle((4.55, 2.95), d, facecolor=rgba("#2563EB", 0.06), edgecolor="#2563EB", lw=1.4, zorder=9))
    ax.text(4.55, 2.95, "直径 1.2 m\n走廊里放得下", ha="center", va="center", fontsize=8.3, color="#2563EB",
            zorder=9)
    ax.add_patch(Circle((3.175, 4.25), d, facecolor="none", edgecolor=DONE_EDGE, lw=1.4, ls=(0, (3, 2)), zorder=9))
    ax.text(3.175, 4.25, "门宽 1.05 m\n圆盘进不去", ha="center", va="center", fontsize=8.3, color=DONE_EDGE,
            zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(2.0, 2.75, "走廊 core", ha="center", va="center", fontsize=9.5, color="#2F5E9E", fontweight="bold",
            zorder=9)
    callout(ax, (3.175, 1.82), "回填带：把 core 外扩 0.6 m 得到，\n会伸进每个房间的前半截", (3.175, 1.05),
            color="#3B6FB6", fs=8.3)
    title(ax, "(b) 开运算切分：split_free()", "半径 0.6 m 的圆盘能扫到的最大连通区域就是走廊 core")
    scalebar(ax)

    # (c) candidates and a confirmed room's floor
    ax = axes[2]
    arena(ax)
    b2 = SIGNS[23]
    rbox = room_box(room_profile(TRUTH, b2.xy, b2.facing, side_cap=ROOM["side_cap"]))
    done = room_box_mask(TRUTH, [rbox])
    cov = CameraCoverage(RES, s)
    wx, wy = cov.candidates(TRUTH, TRUTH_COST, START[:2])
    gx, gy = TRUTH.to_cell(wx, wy)
    in_core, in_done = core[gy, gx], done[gy, gx]
    ax.scatter(wx[in_core & ~in_done], wy[in_core & ~in_done], s=8, color="#2563EB", zorder=7, lw=0)
    ax.scatter(wx[~in_core & ~in_done], wy[~in_core & ~in_done], s=10, facecolor="white", edgecolor="#B7791F",
               lw=0.9, zorder=7)
    ax.scatter(wx[in_done], wy[in_done], s=12, marker="x", color=DONE_EDGE, lw=0.9, zorder=7)
    draw_box(ax, rbox, z=6, alpha=0.7)
    sign(ax, b2)
    callout(ax, (3.55, 4.6), "B2 已确认 → RoomBox：\n从牌子到门框线的整块地板\n不再放站位", (5.05, 3.0),
            color=DONE_EDGE, fs=8.3)
    robot(ax, START)
    title(ax, "(c) 候选站位：candidates()", "可达、离墙 ≥ 0.41 m（cost ≤ 45）的格点，每 0.20 m 取一个")
    scalebar(ax)

    legend_below(fig, axes, [patch(UNKNOWN, "unknown"), patch(WALL, "occupied"),
                             patch(CORE, "走廊 core", edge="#5B8BD0"), patch(BAND, "回填带"),
                             patch(ROOMC, "房间 rooms（≥ 0.5 m²）"), patch(POCKET, "小口袋（0.15–0.5 m²）"),
                             dot("#2563EB", "core 内的候选：两种方法都能用", ms=5),
                             dot("#B7791F", "core 外的候选：只给 Safety net", ms=5, hollow=True),
                             dot(DONE_EDGE, "已确认房间里的候选：剔除", ms=6, marker="x")], ncol=5)
    save(fig, "fig1_grid")


# ---------------------------------------------------------------- figure 2: vision
def fig2_vision():
    r = run()
    s = SETTINGS
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.0), gridspec_kw={"width_ratios": [1.0, 1.08]})
    plt.subplots_adjust(wspace=0.06)

    # (a) one frame
    ax = axes[0]
    lim = ((1.35, 5.0), (2.55, 5.75))
    arena(ax, lim=lim)
    pose = (3.0, 2.85, math.radians(75))
    full, half = 0.5 * s.hfov_rad, 0.5 * s.hfov_rad * s.fov_fraction
    fov(ax, TRUTH, pose, full, color=CAM, alpha=0.05, ls=(0, (3, 2)), max_range=3.4)
    fov(ax, TRUTH, pose, half, color=CAM, alpha=0.13, edge=False)
    angles = pose[2] + np.arange(-half, half + 1e-9, math.radians(s.ray_step_deg))
    dist, kind, ix, iy, bx, by = cast_rays(TRUTH, pose[0], pose[1], angles, s.max_range)
    cosi = incidence_cos(TRUTH, bx, by, angles)
    frontal = cosi >= math.cos(math.radians(s.max_incidence_deg))
    ok = (kind == 1) & frontal & (dist >= s.min_range)
    hx, hy = pose[0] + np.cos(angles) * dist, pose[1] + np.sin(angles) * dist
    for a, d, good in zip(angles, dist, ok):
        ax.plot([pose[0], pose[0] + math.cos(a) * d], [pose[1], pose[1] + math.sin(a) * d],
                color=SEEN if good else FAINT, lw=0.6, alpha=0.75, zorder=8)
    ax.scatter(hx[ok], hy[ok], s=16, color=SEEN, zorder=9, lw=0)
    ax.scatter(hx[~ok], hy[~ok], s=18, marker="x", color=MUTED, zorder=9, lw=1.0)
    robot(ax, pose)
    b2 = SIGNS[23]
    sign(ax, b2, text=False)
    ax.add_patch(FancyArrowPatch(b2.xy, b2.xy + 0.5 * b2.facing, arrowstyle="-|>,head_length=5,head_width=3",
                                 color=VIOLET, lw=2.0, zorder=15))
    callout(ax, b2.xy + np.array([0.1, -0.28]), "ArUco 检测 + PnP\n→ 牌子在地图中的位置与朝向",
            (4.35, 5.05), color=VIOLET, fs=8.5)
    good_i = np.nonzero(ok)[0]
    k = good_i[len(good_i) // 2]
    callout(ax, (hx[k] - 0.15, hy[k] - 0.03), "正对（≤ 50°）且 ≤ 3 m 的墙面\n→ 记入 coverage.seen", (1.95, 5.0),
            color=SEEN, fs=8.5)
    bad = [i for i in np.nonzero(~ok)[0] if kind[i] == 1 and not frontal[i]]
    if bad:
        k = bad[0]
        callout(ax, (hx[k], hy[k]), "斜着看（> 50°）\n不算看清", (4.45, 3.65), color=MUTED, fs=8.5)
    edge = np.array(pose[:2]) + 1.25 * np.array([math.cos(pose[2] + full), math.sin(pose[2] + full)])
    callout(ax, edge, "相机视场 60°，\n只计中间 48°", (1.85, 3.3), color=CAM, fs=8.5)
    title(ax, "(a) 一帧图像在地图上意味着什么", "on_image() 每帧都跑：检测 → PnP → 更新三份数据")
    scalebar(ax)

    # (b) coverage after the start spin
    ax = axes[1]
    grid, _, cov, _, _ = r.snapshots["after_spin"]
    arena(ax, grid)
    unseen = cov.unseen_faces(grid)
    seen = grid.faces & ~unseen
    layer(ax, unseen, UNSEEN, z=6)
    layer(ax, seen, SEEN, z=6)
    robot(ax, START)
    for mid, sg in SIGNS.items():
        sign(ax, sg, alpha=1.0 if mid == 23 else 0.3)
    callout(ax, SIGNS[23].xy + np.array([0.0, -0.5]), "转圈时已看清 B2\n→ 下一轮先去确认它", (4.65, 3.25),
            color=VIOLET, fs=8.5)
    title(ax, "(b) 起步转一圈后：哪些墙面已经被相机看过", "绿色以后不再计分；橙色是还值得去看的墙面")
    scalebar(ax)
    legend_below(fig, axes, [dot(SEEN, "计入：正对且在 3 m 内", ms=5), dot(MUTED, "不计：斜视或太远", ms=6, marker="x"),
                             patch(CAM, "计入的 48° 视窗", alpha=0.3), line(VIOLET, "PnP 估计的牌子朝向"),
                             patch(SEEN, "已看过的墙面"), patch(UNSEEN, "未看过的墙面"), patch(UNKNOWN, "unknown")],
                 ncol=4)
    save(fig, "fig2_vision")


# ---------------------------------------------------------------- figure 3: explore
SAFETY_STOP = "stop_2"   # B2 confirmed; the other rooms are not mapped enough to be pockets yet


def room_look_hits(cov, grid, look):
    """The rays next_room_look() counted for the chosen room (re-traced for drawing)."""
    s = cov.settings
    labels, rooms, core = room_regions(grid, s)
    k = min(rooms, key=lambda k: math.hypot(rooms[k][0][0] - look.centroid[0], rooms[k][0][1] - look.centroid[1]))
    wall_room = cv2.dilate(labels.astype(np.uint16), np.ones((5, 5), np.uint8))
    unseen = cov.unseen_faces(grid)
    half = 0.5 * s.hfov_rad * s.fov_fraction
    angles = look.yaw + np.arange(-half, half + 1e-9, math.radians(s.ray_step_deg))
    wall, _, dist, ix, iy = cov._visible_wall_rays(grid, look.x, look.y, angles)
    hit = wall.copy()
    hit[wall] = unseen[iy[wall], ix[wall]] & (wall_room[iy[wall], ix[wall]] == k)
    return labels, k, core, angles, dist, hit


def fig3_explore():
    r = run()
    s = SETTINGS
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.6))
    plt.subplots_adjust(wspace=0.07)

    # (a) Room look
    ax = axes[0]
    grid, costmap, cov, pose, boxes = r.snapshots["room_look"]
    arena(ax, grid)
    signs_done = [(SIGNS[m].xy, SIGNS[m].facing) for m in boxes]
    look = next_room_look(cov, grid, costmap, pose[:2], (), signs=signs_done)
    labels, k, core, angles, dist, hit = room_look_hits(cov, grid, look)
    done_rooms = sign_rooms(grid, labels, signs_done)
    smooth(ax, core, CORE, z=1)
    for lab in set(np.unique(labels).tolist()) - {0}:
        if lab not in done_rooms:
            smooth(ax, labels == lab, ROOMC if lab == k else POCKET, z=1.5)
    for b in boxes.values():
        draw_box(ax, b)
    unseen = cov.unseen_faces(grid)
    wall_room = cv2.dilate(labels.astype(np.uint16), np.ones((5, 5), np.uint8))
    layer(ax, unseen & (wall_room == k), UNSEEN, z=6)
    wx, wy = cov.candidates(grid, costmap, pose[:2])
    gx, gy = grid.to_cell(wx, wy)
    inc = core[gy, gx]
    ax.scatter(wx[inc], wy[inc], s=5, color="#2563EB", alpha=0.45, lw=0, zorder=7)
    fov(ax, grid, (look.x, look.y, look.yaw), 0.5 * s.hfov_rad * s.fov_fraction, color=STEP["room"], alpha=0.10,
        edge=False)
    for a, d, h in zip(angles, dist, hit):
        if h:
            ax.plot([look.x, look.x + math.cos(a) * d], [look.y, look.y + math.sin(a) * d],
                    color=STEP["room"], lw=0.6, alpha=0.65, zorder=8)
    robot(ax, pose, hollow=True, arrow=0)
    robot(ax, (look.x, look.y, look.yaw), color=STEP["room"])
    travel(ax, pose[:2], (look.x, look.y))
    callout(ax, (look.x + 0.12, look.y + 0.05),
            f"站在门外往房间里看\ngain = {look.gain:.0f} 条射线（≥ 8 才去）\nscore = gain / (1 + 0.5 × 距离)",
            (look.x + 2.0, look.y + 0.35), color=STEP["room"], fs=8.5)
    for m in boxes:
        sign(ax, SIGNS[m])
    title(ax, "(a) ③-1 Room look：next_room_look()", "站位只在走廊 core；只数“某一个未看房间”的未见墙面")
    scalebar(ax)

    # (b) Safety net
    ax = axes[1]
    grid, costmap, cov, pose, boxes = r.snapshots[SAFETY_STOP]
    arena(ax, grid)
    signs_done = [(SIGNS[m].xy, SIGNS[m].facing) for m in boxes]
    nxt = cov.next_view(grid, costmap, pose[:2], mode="all", signs=signs_done, room_boxes=list(boxes.values()))
    core, pockets = split_free(grid, s.pocket_opening_radius, s.pocket_min_area)
    _, plabels = cv2.connectedComponents(pockets.astype(np.uint8), connectivity=8)
    done = np.isin(plabels, list(sign_rooms(grid, plabels, signs_done))) | room_box_mask(grid, list(boxes.values()))
    near_done = cv2.dilate(done.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near_pocket = cv2.dilate(pockets.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    smooth(ax, pockets & ~done, POCKET, z=1)
    for b in boxes.values():
        draw_box(ax, b)
    unseen = cov.unseen_faces(grid) & ~near_done
    layer(ax, unseen & near_pocket, "#C2410C", z=6)
    layer(ax, unseen & ~near_pocket, "#F2A774", z=6)
    wx, wy = cov.candidates(grid, costmap, pose[:2])
    gx, gy = grid.to_cell(wx, wy)
    keep, inside = ~done[gy, gx], pockets[gy, gx]
    ax.scatter(wx[keep & ~inside], wy[keep & ~inside], s=5, color=STEP["safety"], alpha=0.55, lw=0, zorder=7)
    ax.scatter(wx[keep & inside], wy[keep & inside], s=9, facecolor="white", edgecolor=STEP["safety"], lw=0.7,
               alpha=0.8, zorder=7)
    goal = nxt[:3]
    fov(ax, grid, goal, 0.5 * s.hfov_rad * s.fov_fraction, color=STEP["safety"], alpha=0.16)
    robot(ax, pose, hollow=True, arrow=0)
    robot(ax, goal, color=STEP["safety"])
    travel(ax, pose[:2], goal[:2])
    callout(ax, (goal[0] - 0.05, goal[1] - 0.14), f"tier = {nxt[5]}：这间房还没扫全，\n还没被切成口袋，所以算走廊\ngain = {nxt[3]:.0f}（≥ 2 才去）",
            (goal[0] + 1.45, goal[1] + 0.95), color=STEP["safety"], fs=8.5)
    for m in boxes:
        sign(ax, SIGNS[m])
    unk = grid.unknown & (TRUTH.data >= 0) & ~TRUTH.occupied
    if unk.any():
        ys, xs = np.nonzero(unk)
        wxu, wyu = grid.to_world(xs, ys)
        j = int(np.argmin((wxu - 5.4) ** 2 + (wyu - 5.0) ** 2))
        callout(ax, (wxu[j], wyu[j]), "射线停在 unknown：每条 +0.3\n（让地图继续长）", (4.75, 4.65),
                color="#6D5BA6", fs=8.3)
    title(ax, "(b) ③-2 Safety net：next_view(mode='all')", "没有房间可看时才用；所有未见墙面和 unknown 都计分")
    scalebar(ax)

    # (c) interrupted while driving
    ax = axes[2]
    i = next(i for i, st in enumerate(r.stops) if st.interrupted_by is not None)
    st, nxt_stop = r.stops[i], r.stops[i + 1]
    arena(ax, lim=((0.25, 4.25), (1.55, 5.75)))
    pts = np.array(st.path + [st.reached[:2]])
    ax.plot(pts[:, 0], pts[:, 1], color=STEP["room"], lw=2.6, zorder=7, solid_capstyle="round")
    ax.plot([st.reached[0], st.goal[0]], [st.reached[1], st.goal[1]], color=STEP["room"], lw=1.6,
            ls=(0, (2, 2)), zorder=7)
    robot(ax, st.goal, color=STEP["room"], hollow=True, arrow=0)
    sg = SIGNS[st.interrupted_by]
    ax.plot([st.reached[0], sg.xy[0]], [st.reached[1], sg.xy[1]], color=VIOLET, lw=1.2, ls=(0, (1, 2)), zorder=8)
    robot(ax, st.reached, color=STEP["room"], arrow=0.25)
    pts2 = np.array(nxt_stop.path + [nxt_stop.reached[:2]])
    ax.plot(pts2[:, 0], pts2[:, 1], color=STEP["confirm"], lw=2.6, zorder=7, solid_capstyle="round")
    robot(ax, nxt_stop.reached, color=STEP["confirm"])
    sign(ax, sg)
    callout(ax, (st.goal[0] + 0.12, st.goal[1]), "原定的 Room look 站位\n（放弃）", (3.3, 4.6), color=STEP["room"],
            fs=8.5)
    callout(ax, (st.reached[0] + 0.12, st.reached[1]), f"途中第一次看清 {sg.station}\n→ 取消导航，原地停下",
            (3.3, 2.55), color=VIOLET, fs=8.5)
    callout(ax, (nxt_stop.reached[0] - 0.12, nxt_stop.reached[1]), "下一轮：待确认牌子\n优先级最高 → ④",
            (0.95, 2.35), color=STEP["confirm"], fs=8.5)
    title(ax, "(c) 赶路时看到新牌子：立即打断", "navigate() 每 0.1 s 检查一次 pending_id()")
    scalebar(ax)

    legend_below(fig, axes, [patch(CORE, "走廊 core"), patch(ROOMC, "这次要看的房间"),
                             patch(POCKET, "其他房间 / 口袋"), patch(DONE, "已确认房间（屏蔽）", edge=DONE_EDGE),
                             patch(UNSEEN, "Room look 计分的墙"), patch("#C2410C", "Safety net：房间墙 ×3"),
                             patch("#F2A774", "Safety net：走廊墙 ×1"), patch(UNKNOWN, "unknown（+0.3/条）"),
                             dot(MUTED, "上一站", hollow=True)], ncol=5)
    save(fig, "fig3_explore")


# ---------------------------------------------------------------- figure 4: entrance view pose
def entrance(sg, grid=TRUTH, costmap=TRUTH_COST):
    prof = room_profile(grid, sg.xy, sg.facing, side_cap=ROOM["side_cap"])
    view = view_pose(grid, costmap, prof, outside_margin=ROOM["outside_margin"], min_outside=ROOM["min_outside"],
                     max_outside=ROOM["max_outside"], max_view_angle_deg=ROOM["max_view_angle_deg"],
                     max_cost=ROOM["view_max_cost"])
    return prof, view


ZOOM = ((0.2, 3.25), (2.45, 5.75))


def fig4_view_pose():
    sg = target_sign()
    prof, view = entrance(sg)
    td = prof.t_door
    lo, hi = td + ROOM["min_outside"], td + ROOM["max_outside"]
    pref = td + ROOM["outside_margin"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.9), gridspec_kw={"width_ratios": [1.0, 1.1]})
    plt.subplots_adjust(wspace=0.14)

    ax = axes[0]
    arena(ax, lim=ZOOM)
    perp = prof.perp
    for t, lft, rgt in zip(prof.t, prof.left, prof.right):
        if t < 0.25 or abs(t * 10 - round(t * 10)) > 1e-6:
            continue
        c = prof.point(t)
        col = "#10B981" if max(lft, rgt) >= ROOM["side_cap"] - 1e-6 else "#94A3B8"
        for side, ext in ((1, lft), (-1, rgt)):
            e = c + side * perp * ext
            ax.plot([c[0], e[0]], [c[1], e[1]], color=col, lw=0.9, alpha=0.85, zorder=7)
    a, b = prof.point(0.0), prof.point(prof.t_end)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=VIOLET, lw=1.4, ls=(0, (5, 3)), zorder=8)
    d0, d1 = prof.point(td, 1.35), prof.point(td, -1.45)
    ax.plot([d0[0], d1[0]], [d0[1], d1[1]], color=DOOR, lw=2.2, ls=(0, (6, 2, 1, 2)), zorder=9)
    ax.text(d1[0] + 0.03, d1[1] - 0.1, f"门框线  t_door = {td:.2f} m", fontsize=9, color=DOOR, zorder=9,
            fontweight="bold", va="top")
    band = np.array([prof.point(lo, 0.3), prof.point(hi, 0.3), prof.point(hi, -0.3), prof.point(lo, -0.3)])
    ax.add_patch(Polygon(band, closed=True, facecolor=rgba(STEP["confirm"], 0.12), edgecolor=STEP["confirm"],
                         lw=1.0, ls=(0, (3, 2)), zorder=8))
    robot(ax, view, color=STEP["confirm"])
    sign(ax, sg)
    callout(ax, prof.point(0.9, -0.75), "房间里：左右两侧\n都被墙挡住", (0.85, 4.9), color="#64748B", fs=8.5)
    callout(ax, prof.point(td + 0.25, 1.2), "出了门：一侧能伸到\nside_cap = 2 m", (2.65, 2.95), color="#0E9F6E",
            fs=8.5)
    callout(ax, prof.point(hi - 0.05, -0.3), "view_pose 搜索带：门外 0.30–1.00 m，\n横向 ±0.30 m，偏好门外 0.45 m",
            (1.15, 2.72), color=STEP["confirm"], fs=8.3)
    callout(ax, prof.point(1.1, 0.0), "沿牌子法向\n= 房间轴线", (2.7, 5.05), color=VIOLET, fs=8.5)
    title(ax, f"(a) 地图上：room_profile() → view_pose()（{sg.label}）",
          "从牌子沿法向往外走，每 5 cm 向左右各打一条射线（图中每 10 cm 画一条）")
    scalebar(ax)

    ax = axes[1]
    ax.axvspan(lo, hi, color=STEP["confirm"], alpha=0.10, lw=0)
    ax.axvline(pref, color=STEP["confirm"], lw=1.0)
    ax.axhline(ROOM["side_cap"], color=FAINT, lw=1.0, ls=(0, (4, 3)))
    ax.axvline(td, color=DOOR, lw=2.0, ls=(0, (6, 2, 1, 2)))
    ax.plot(prof.t, prof.left, color="#0F766E", lw=2.4, label="左侧 left(t)")
    ax.plot(prof.t, prof.right, color="#B45309", lw=2.4, ls=(0, (5, 2)), label="右侧 right(t)")
    ax.set_xlim(0, prof.t_end + 0.05)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("t：沿房间轴线离开牌子的距离 (m)", color=INK)
    ax.set_ylabel("侧向可走距离 (m)", color=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#EEF0F3", lw=0.8)
    ax.text(0.08, ROOM["side_cap"] + 0.07, "side_cap = 2.0 m：一侧到这么远 = 已经到走廊", fontsize=8.8, color=MUTED)
    ax.text(td - 0.06, 2.32, "第一次有一侧连续 ≥ 0.10 m\n达到 2 m → 门框线", ha="right", va="center", fontsize=9,
            color=DOOR)
    ax.text(0.5 * (lo + hi), 0.25, "view_pose\n搜索带", ha="center", fontsize=9, color=STEP["confirm"])
    ax.text(0.55, 0.32, "房间里", ha="center", fontsize=9.5, color="#64748B")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9.2, ncol=2)
    title(ax, "(b) 侧向剖面：门框线是怎么找到的", "同一次 room_profile() 的 left(t) / right(t)")
    save(fig, "fig4_view_pose")


# ---------------------------------------------------------------- figure 5: parking
def fig5_park():
    r = run()
    sg = target_sign()
    prof, view = entrance(sg)
    park, method = park_pose(TRUTH, TRUTH_COST, prof, view, back_clearance=ROOM["back_clearance"],
                             door_clearance=ROOM["door_clearance"], side_clearance=ROOM["side_clearance"])
    td = prof.t_door
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 7.0))
    plt.subplots_adjust(wspace=0.08)

    # (a) camera + LiDAR at the entrance
    ax = axes[0]
    arena(ax, lim=ZOOM)
    origin = np.array(view[:2])
    true_range = float(np.linalg.norm(sg.xy - origin))
    b_true = math.atan2(sg.xy[1] - origin[1], sg.xy[0] - origin[0])
    cam_est = origin + (true_range - 0.15) * np.array([math.cos(b_true + 0.03), math.sin(b_true + 0.03)])
    bearing = math.atan2(cam_est[1] - origin[1], cam_est[0] - origin[0])
    cam_range = float(np.linalg.norm(cam_est - origin))
    lidar = []
    for a in np.linspace(bearing - math.radians(3), bearing + math.radians(3), 7):
        d = float(cast_rays(TRUTH, *origin, [a], 4.0)[0][0])
        lidar.append(d)
        ax.plot([origin[0], origin[0] + d * math.cos(a)], [origin[1], origin[1] + d * math.sin(a)],
                color="#DC2626", lw=0.8, alpha=0.55, zorder=7)
    lidar_range = float(np.median(lidar))
    fused = origin + lidar_range * np.array([math.cos(bearing), math.sin(bearing)])
    ax.plot([origin[0], cam_est[0]], [origin[1], cam_est[1]], color=VIOLET, lw=2.2, zorder=8)
    sign(ax, sg, text=False, z=10)
    ax.scatter(*cam_est, s=46, color=VIOLET, zorder=12, edgecolor="white", lw=1)
    ax.scatter(*fused, s=150, marker="*", color="#DC2626", zorder=13, edgecolor="white", lw=0.8)
    robot(ax, view, color=STEP["confirm"])
    callout(ax, cam_est + np.array([-0.04, -0.02]), f"相机 PnP：方向 + 身份\n距离 {cam_range:.2f} m",
            (0.95, 4.55), color=VIOLET, fs=8.5)
    callout(ax, fused + np.array([0.07, 0.0]),
            f"LiDAR 同方向 ±3° 中位数 {lidar_range:.2f} m\n相差 ≤ 0.3 m → 用 LiDAR 的距离", (2.45, 5.25),
            color="#DC2626", fs=8.5)
    callout(ax, (view[0] + 0.1, view[1] - 0.06), "回到 refined_view_pose\n先连读 3 帧：确认是目标牌子",
            (2.35, 2.85), color=STEP["confirm"], fs=8.5)
    title(ax, f"(a) 门口复核 + 相机/LiDAR 融合（目标：{sg.label}）", "相机误差为示意值；融合规则与代码一致")
    scalebar(ax)

    # (b) parking pose
    ax = axes[1]
    arena(ax, lim=ZOOM)
    lo, hi = ROOM["back_clearance"], td - ROOM["door_clearance"]
    perp = prof.perp
    left, right = prof.extents_at(0.5 * (lo + hi))
    sc = ROOM["side_clearance"]
    elo, ehi = max(-0.4, -(right - sc)), min(0.4, left - sc)
    zone = np.array([prof.point(lo, ehi), prof.point(hi, ehi), prof.point(hi, elo), prof.point(lo, elo)])
    ax.add_patch(Polygon(zone, closed=True, facecolor=rgba(STEP["park"], 0.12), edgecolor=STEP["park"], lw=1.2,
                         ls=(0, (4, 2)), zorder=6))
    ax.plot(*np.array([prof.point(td, -1.45), prof.point(td, 0.5)]).T, color=DOOR, lw=2.0,
            ls=(0, (6, 2, 1, 2)), zorder=7)
    ax.text(*(prof.point(td, -1.45) + np.array([0.03, -0.1])), f"门框线 {td:.2f} m", fontsize=8.8, color=DOOR,
            va="top")

    def dim(p0, p1, text, offset, ha="right"):
        ax.annotate("", xy=p1, xytext=p0, zorder=9,
                    arrowprops=dict(arrowstyle="<->,head_length=0.35,head_width=0.18", color=INK, lw=0.9,
                                    shrinkA=0, shrinkB=0))
        ax.text(*(0.5 * (np.asarray(p0) + np.asarray(p1)) + offset), text, fontsize=8.6, color=INK,
                ha=ha, va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    e = elo - 0.12
    dim(prof.point(0.04, e), prof.point(lo, e), f"离后墙 ≥ {lo:.2f} m", np.array([-0.06, 0]))
    dim(prof.point(hi, e), prof.point(td, e), f"门内 ≥ {ROOM['door_clearance']:.2f} m", np.array([-0.06, 0]))
    tm = 0.5 * (lo + hi)
    dim(prof.point(tm, ehi), prof.point(tm, left), f"侧墙 ≥ {sc:.2f} m", np.array([0.0, -0.13]), ha="center")
    path = np.array(r.stops[-1].path + [park[:2]])
    ax.plot(path[:, 0], path[:, 1], color=STEP["park"], lw=2.0, zorder=8, ls=(0, (4, 2)))
    robot(ax, view, color=STEP["confirm"], hollow=True)
    robot(ax, park, color=STEP["park"])
    sign(ax, sg)
    callout(ax, (park[0] - 0.12, park[1] - 0.05), f"park_pose（{method}）\n偏好 t = t_door / 2，Nav2 代价低",
            (0.95, 3.2), color=STEP["park"], fs=8.5)
    title(ax, "(b) 房间里的停车位：park_pose()", "红框 = 同时满足三条间距的区域，挑离偏好点近、代价低的一格")
    scalebar(ax)
    legend_below(fig, axes, [line(VIOLET, "相机：方向与距离"), line("#DC2626", "LiDAR 光束（±3°）"),
                             dot("#DC2626", "融合后的牌子位置", marker="*", ms=11),
                             dot(STEP["confirm"], "门口 view pose", ms=8, hollow=True), dot(STEP["park"], "停车位", ms=8),
                             patch(STEP["park"], "可停区域", alpha=0.15, edge=STEP["park"])], ncol=6)
    save(fig, "fig5_park")


FIGURES = {"0": fig0_overview, "1": fig1_grid, "2": fig2_vision, "3": fig3_explore,
           "4": fig4_view_pose, "5": fig5_park}

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGURES:
        FIGURES[key]()
