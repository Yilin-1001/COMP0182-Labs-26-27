"""Footprint collision checks for creeping away from a wall with direct velocity commands.

Nav2's behaviours refuse to move once the footprint touches the wall zone, so the blind
search escapes with its own Twist commands. These functions predict where the LiDAR
returns would be relative to the controller footprint (a rectangle around base_footprint:
front, rear, half width) after a short unicycle motion, and pick the first candidate
command that keeps them outside it.
"""

from __future__ import annotations

import math

import numpy as np


def footprint_clearance(px, py, front: float, rear: float, half: float) -> float:
    """Smallest signed distance from the points to the footprint rectangle (negative: inside)."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    if px.size == 0:
        return math.inf
    dx = np.maximum(px - front, -rear - px)   # > 0 outside along x
    dy = np.abs(py) - half                     # > 0 outside along y
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = np.minimum(np.maximum(dx, dy), 0.0)
    return float(np.min(np.where((dx > 0) | (dy > 0), outside, inside)))


def moved(px, py, v: float, w: float, t: float):
    """The points in the robot frame after driving (v, w) for t seconds (unicycle)."""
    theta = w * t
    if abs(w) < 1e-6:
        cx, cy = v * t, 0.0
    else:
        cx, cy = v / w * math.sin(theta), v / w * (1.0 - math.cos(theta))
    c, s = math.cos(theta), math.sin(theta)
    qx, qy = np.asarray(px) - cx, np.asarray(py) - cy
    return c * qx + s * qy, -s * qx + c * qy


def motion_clearance(px, py, footprint, v, w, horizon=0.5, steps=5) -> float:
    """Smallest footprint clearance along the predicted motion."""
    front, rear, half = footprint
    return min(footprint_clearance(*moved(px, py, v, w, horizon * k / steps), front, rear, half)
               for k in range(1, steps + 1))


def choose_twist(px, py, footprint, v, w, margin=0.015, horizon=0.5):
    """First safe command of: (v, w), (v, w/2), (v, 0), (0, w), (-v, 0); None if none is.

    Safe: the motion keeps every LiDAR return at least `margin` outside the footprint, or,
    when one is nearer than that already, does not bring any closer than it is now.
    """
    front, rear, half = footprint
    now = footprint_clearance(px, py, front, rear, half)
    need = min(margin, now - 0.002)
    for cv, cw in ((v, w), (v, w / 2), (v, 0.0), (0.0, w), (-v, 0.0)):
        if abs(cv) < 1e-9 and abs(cw) < 1e-9:
            continue
        if motion_clearance(px, py, footprint, cv, cw, horizon) >= need:
            return cv, cw
    return None
