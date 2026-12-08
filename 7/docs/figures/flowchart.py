"""Drawing helpers shared by every flowchart in this folder (code-flowcharts skill).

A diagram script places boxes and diamonds on a grid by hand and joins them with
right-angled polylines, so loops run along side "buses" instead of crossing the chart:

    from flowchart import Flow
    f = Flow()
    f.box("start", 0, 0, "Start", kind="good")
    f.box("spin", 0, -1.1, "Initial spin", "360 degrees in place")
    f.path([f.port("start", "s"), f.port("spin", "n")])
    f.save(__file__)            # writes <script>.png and <script>.pdf next to the script

Box sizes follow their text, at one fixed scale, so fonts are the same size in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})

STYLE = {  # fill, edge
    "action":   ("#E8F0FA", "#3B6EA5"),
    "decide":   ("#FFF6E0", "#B8860B"),
    "good":     ("#E6F4EA", "#2E7D32"),
    "bad":      ("#FDECEA", "#C62828"),
    "fallback": ("#FDF1E7", "#D8650D"),   # recovery or safety net
    "data":     ("#F5F5F5", "#8A8A8A"),   # data, files, outside programs
}
LINE = "#4D4D4D"
MONO = "DejaVu Sans Mono"
SCALE = 0.62          # inches per diagram unit
TITLE_PT, DETAIL_PT, LABEL_PT = 10.5, 8.5, 9


class Flow:
    def __init__(self):
        self.fig = plt.figure(figsize=(10, 10))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.renderer = self.fig.canvas.get_renderer()
        self.nodes = {}
        self.xs, self.ys = [], []

    # ------------------------------------------------------------------ helpers
    def _extent(self, text):
        """(width, height) of a text artist in diagram units."""
        bb = text.get_window_extent(self.renderer)
        return bb.width / self.fig.dpi / SCALE, bb.height / self.fig.dpi / SCALE

    def _grow(self, x0, y0, x1, y1):
        self.xs += [x0, x1]
        self.ys += [y0, y1]

    # ------------------------------------------------------------------ shapes
    def box(self, name, x, y, title, detail="", kind="action", w=None, h=None,
            mono=False, expand=False, tag=None):
        """Rounded box: bold title over smaller detail lines.

        mono: title in a monospace font (function names). expand: thick border,
        meaning "this step is drawn in another figure". tag: small grey text
        above the top-left corner (e.g. the source file).
        """
        fill, edge = STYLE[kind]
        t = self.ax.text(x, y, title, ha="center", va="center", fontsize=TITLE_PT, fontweight="bold",
                         family=MONO if mono else None, zorder=4)
        d = None
        tw, th = self._extent(t)
        dw = dh = 0.0
        if detail:
            d = self.ax.text(x, y, detail, ha="center", va="center", fontsize=DETAIL_PT, color="#333333",
                             zorder=4, linespacing=1.25)
            dw, dh = self._extent(d)
        gap = 0.06 if detail else 0.0
        w = w or max(tw, dw) + 0.5
        h = h or th + gap + dh + 0.3
        top = y + (th + gap + dh) / 2
        t.set_position((x, top - th / 2))
        if d is not None:
            d.set_position((x, top - th - gap - dh / 2))
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                         boxstyle="round,pad=0,rounding_size=0.14",
                                         fc=fill, ec=edge, lw=2.6 if expand else 1.3, zorder=3))
        if tag:
            self.ax.text(x - w / 2 + 0.08, y + h / 2 + 0.04, tag, ha="left", va="bottom", fontsize=7.5,
                         color="#666666", style="italic", zorder=4)
        self.nodes[name] = (x, y, w / 2, h / 2)
        self._grow(x - w / 2, y - h / 2, x + w / 2, y + h / 2 + (0.25 if tag else 0))
        return w, h

    def diamond(self, name, x, y, text, w=None, h=None, mono=False):
        fill, edge = STYLE["decide"]
        t = self.ax.text(x, y, text, ha="center", va="center", fontsize=DETAIL_PT + 0.5, zorder=4,
                         linespacing=1.15, family=MONO if mono else None)
        tw, th = self._extent(t)
        # a centred tw x th rectangle fits inside the rhombus when tw/w + th/h <= 1
        if w is None:
            w = max(2.3, (tw + 1.8 * th) / 0.82)
        h = h or max(1.05, w / 1.8)
        self.ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                                  closed=True, fc=fill, ec=edge, lw=1.3, zorder=3))
        self.nodes[name] = (x, y, w / 2, h / 2)
        self._grow(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        return w, h

    def dot(self, name, x, y):
        """Junction where lines meet (e.g. the top of a loop)."""
        self.ax.add_patch(Circle((x, y), 0.09, color=LINE, zorder=3))
        self.nodes[name] = (x, y, 0.09, 0.09)
        self._grow(x - 0.1, y - 0.1, x + 0.1, y + 0.1)

    def group(self, x0, y0, x1, y1, title):
        """Light background panel, e.g. "inside entrance_plan()"."""
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.2",
                                         fc="#FAFAFA", ec="#B0B0B0", lw=1.0, ls=(0, (4, 3)), zorder=1))
        self.ax.text(x0 + 0.15, y1 - 0.12, title, ha="left", va="top", fontsize=LABEL_PT, color="#555555",
                     style="italic", zorder=2)
        self._grow(x0, y0, x1, y1)

    def port(self, name, side, dx=0.0, dy=0.0):
        x, y, hw, hh = self.nodes[name]
        px, py = {"n": (x, y + hh), "s": (x, y - hh), "e": (x + hw, y), "w": (x - hw, y)}[side]
        return px + dx, py + dy

    # ------------------------------------------------------------------ lines and text
    def path(self, points, label=None, at=0, offset=(0.12, -0.02), ha="left", arrow=True, dashed=False):
        """Polyline through points; arrow head on the last segment; label near segment `at`."""
        xs, ys = zip(*points)
        ls = (0, (4, 3)) if dashed else "-"
        self.ax.plot(xs, ys, color=LINE, lw=1.2, ls=ls, zorder=2, solid_capstyle="butt")
        if arrow:
            self.ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                             arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                                             color=LINE, lw=1.2, shrinkA=0, shrinkB=0))
        self._grow(min(xs), min(ys), max(xs), max(ys))
        if label:
            (x0, y0), (x1, y1) = points[at], points[at + 1]
            self.label((x0 + x1) / 2 + offset[0], (y0 + y1) / 2 + offset[1], label, ha=ha)

    def label(self, x, y, text, ha="left", rotation=0, color="#222222"):
        t = self.ax.text(x, y, text, fontsize=LABEL_PT, ha=ha, va="center", color=color, style="italic",
                         rotation=rotation, zorder=4, bbox=dict(fc="white", ec="none", pad=0.6),
                         linespacing=1.15)
        w, h = self._extent(t)  # the extent of rotated text is already rotated
        x0 = x - w if ha == "right" else x - w / 2 if ha == "center" else x
        self._grow(x0, y - h / 2, x0 + w, y + h / 2)

    def bus_label(self, x, y, text, side="left"):
        """Rotated grey caption beside a vertical bus line."""
        if side == "left":
            self.label(x - 0.12, y, text, ha="right", rotation=90, color="#555555")
        else:
            self.label(x + 0.12, y, text, ha="left", rotation=-90, color="#555555")

    # ------------------------------------------------------------------ output
    def save(self, script):
        pad = 0.2
        x0, x1 = min(self.xs) - pad, max(self.xs) + pad
        y0, y1 = min(self.ys) - pad, max(self.ys) + pad
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        self.fig.set_size_inches((x1 - x0) * SCALE, (y1 - y0) * SCALE)
        out = Path(script).with_suffix("")
        for ext, kw in (("png", {"dpi": 200}), ("pdf", {})):
            self.fig.savefig(f"{out}.{ext}", **kw)
        plt.close(self.fig)
        try:
            shown = out.resolve().relative_to(Path(__file__).resolve().parent)
        except ValueError:
            shown = out
        print(f"{shown}.png, .pdf")
