"""Step 1: distance functions against dense brute-force sampling."""

import math
import random

import numpy as np
import pytest

from exercises.supplied.paths import minimum_distance
from marl_swap.geometry import (
    point_segment_distance, segment_segment_distance, segment_to_pixel_squares_distance,
    sync_min_distance,
)

SAMPLES = 2001


def _points(a, b, n=SAMPLES):
    t = np.linspace(0, 1, n)[:, None]
    return np.asarray(a) + t * (np.asarray(b) - np.asarray(a))


def _box_distance(points, box):
    x0, y0, x1, y1 = box
    ex = np.maximum(np.maximum(x0 - points[:, 0], 0), points[:, 0] - x1)
    ey = np.maximum(np.maximum(y0 - points[:, 1], 0), points[:, 1] - y1)
    return np.hypot(ex, ey)


def test_point_segment_distance_cases():
    assert point_segment_distance((0, 1), (-1, 0), (1, 0)) == pytest.approx(1)
    assert point_segment_distance((3, 4), (0, 0), (0, 0)) == pytest.approx(5)
    assert point_segment_distance((2, 1), (-1, 0), (1, 0)) == pytest.approx(math.sqrt(2))


def test_segment_segment_distance_against_sampling():
    rng = random.Random(182)
    for _ in range(300):
        a0, a1, b0, b1 = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(4)]
        if rng.random() < 0.2:
            b1 = b0  # a waiting robot
        pa, pb = _points(a0, a1, 401), _points(b0, b1, 401)
        brute = np.min(np.hypot(*(pa[:, None, :] - pb[None, :, :]).transpose(2, 0, 1)))
        exact = segment_segment_distance(a0, a1, b0, b1)
        assert exact <= brute + 1e-12
        assert brute - exact < 0.01


def test_crossing_and_touching_segments_have_zero_distance():
    assert segment_segment_distance((0, 0), (1, 1), (0, 1), (1, 0)) == 0
    assert segment_segment_distance((0, 0), (1, 0), (1, 0), (1, 1)) == 0
    assert segment_segment_distance((0, 0), (1, 0), (2, 0), (3, 0)) == pytest.approx(1)


def test_sync_distance_is_lab8_minimum_distance():
    a0, a1, b0, b1 = (0.0, 0.0), (0.15, 0.0), (0.45, 0.0), (0.6, 0.0)
    assert sync_min_distance(a0, a1, b0, b1) == pytest.approx(minimum_distance(a0, a1, b0, b1))
    assert sync_min_distance(a0, a1, b0, b1) == pytest.approx(0.45)
    assert segment_segment_distance(a0, a1, b0, b1) == pytest.approx(0.30)  # the convoy case


def test_slanted_segments_to_pixel_squares_against_sampling():
    """The rotated-map case: oblique segments against axis-aligned 5 cm pixels."""
    rng = random.Random(7)
    for _ in range(200):
        squares = []
        for _ in range(rng.randint(1, 30)):
            x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
            squares.append((x, y, x + 0.05, y + 0.05))
        a = (rng.uniform(-1, 1), rng.uniform(-1, 1))
        angle = rng.uniform(0, 2 * math.pi)
        b = (a[0] + 0.15 * math.cos(angle), a[1] + 0.15 * math.sin(angle))
        samples = _points(a, b)
        brute = min(_box_distance(samples, box).min() for box in squares)
        exact = segment_to_pixel_squares_distance(a, b, squares)
        assert exact <= brute + 1e-12
        assert brute - exact < 1e-3


def test_segment_through_a_square_is_zero():
    square = [(0.0, 0.0, 0.05, 0.05)]
    assert segment_to_pixel_squares_distance((-0.1, 0.025), (0.2, 0.025), square) == 0
    assert segment_to_pixel_squares_distance((0.01, 0.01), (0.01, 0.01), square) == 0
    assert segment_to_pixel_squares_distance((0.1, 0.0), (0.1, 0.05), square) == pytest.approx(0.05)
