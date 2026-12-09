"""Distances in arena_grid metres (PLAN §3.3). Compare with ``>= threshold - EPS``."""

from __future__ import annotations

EPS = 1e-10
Point = tuple[float, float]


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    raise NotImplementedError


def segment_segment_distance(a0: Point, a1: Point, b0: Point, b1: Point) -> float:
    """Static closest distance between two segments (the asynchronous, conservative test)."""
    raise NotImplementedError


def sync_min_distance(a0: Point, a1: Point, b0: Point, b1: Point) -> float:
    """Closest distance when both move at the same fraction of their edge (Lab 8 model)."""
    raise NotImplementedError


def segment_to_pixel_squares_distance(a: Point, b: Point, squares) -> float:
    """Distance from a segment to a set of closed axis-aligned squares (x0, y0, x1, y1)."""
    raise NotImplementedError
