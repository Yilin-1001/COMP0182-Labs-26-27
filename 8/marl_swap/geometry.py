"""Distances in arena_grid metres (PLAN §3.3). Compare with ``>= threshold - EPS``."""

from __future__ import annotations

import math

import numpy as np

from exercises.supplied.paths import minimum_distance

EPS = 1e-10
Point = tuple[float, float]


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0
    if length2 > 0:
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _orientation(p: Point, q: Point, r: Point) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _on_segment(p: Point, a: Point, b: Point) -> bool:
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segments_intersect(a0: Point, a1: Point, b0: Point, b1: Point) -> bool:
    d1, d2 = _orientation(b0, b1, a0), _orientation(b0, b1, a1)
    d3, d4 = _orientation(a0, a1, b0), _orientation(a0, a1, b1)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and 0 not in (d1, d2, d3, d4):
        return True
    return ((abs(d1) <= EPS and _on_segment(a0, b0, b1))
            or (abs(d2) <= EPS and _on_segment(a1, b0, b1))
            or (abs(d3) <= EPS and _on_segment(b0, a0, a1))
            or (abs(d4) <= EPS and _on_segment(b1, a0, a1)))


def segment_segment_distance(a0: Point, a1: Point, b0: Point, b1: Point) -> float:
    """Static closest distance between two segments (the asynchronous, conservative test).

    A point (a wait) is a segment with equal ends.
    """
    if segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(point_segment_distance(a0, b0, b1), point_segment_distance(a1, b0, b1),
               point_segment_distance(b0, a0, a1), point_segment_distance(b1, a0, a1))


def sync_min_distance(a0: Point, a1: Point, b0: Point, b1: Point) -> float:
    """Closest distance when both move at the same fraction of their edge (Lab 8 model)."""
    return minimum_distance(a0, a1, b0, b1)


def segment_to_pixel_squares_distance(a: Point, b: Point, squares) -> float:
    """Distance from segment ab to the nearest of the closed squares (x0, y0, x1, y1).

    Zero if the segment touches or crosses a square. Otherwise the closest pair
    involves an end of the segment or a corner of a square.
    """
    sq = np.asarray(squares, dtype=float).reshape(-1, 4)
    if len(sq) == 0:
        return math.inf
    x0, y0, x1, y1 = sq.T
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay

    # 1. intersection: Liang–Barsky clipping of the segment against every square
    t_lo = np.zeros(len(sq))
    t_hi = np.ones(len(sq))
    hit = np.ones(len(sq), dtype=bool)
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if p == 0:
            hit &= q >= -EPS
        else:
            t = q / p
            if p < 0:
                t_lo = np.maximum(t_lo, t)
            else:
                t_hi = np.minimum(t_hi, t)
    hit &= t_lo <= t_hi + EPS
    if hit.any():
        return 0.0

    # 2. segment ends to squares
    def point_to_boxes(px, py):
        ex = np.maximum(np.maximum(x0 - px, 0.0), px - x1)
        ey = np.maximum(np.maximum(y0 - py, 0.0), py - y1)
        return np.hypot(ex, ey)

    best = min(point_to_boxes(ax, ay).min(), point_to_boxes(*b).min())

    # 3. square corners to the segment
    corners = np.concatenate([np.stack([x0, y0], 1), np.stack([x1, y0], 1),
                              np.stack([x0, y1], 1), np.stack([x1, y1], 1)])
    length2 = dx * dx + dy * dy
    if length2 > 0:
        t = np.clip(((corners[:, 0] - ax) * dx + (corners[:, 1] - ay) * dy) / length2, 0, 1)
        best = min(best, np.hypot(corners[:, 0] - ax - t * dx, corners[:, 1] - ay - t * dy).min())
    return float(best)
