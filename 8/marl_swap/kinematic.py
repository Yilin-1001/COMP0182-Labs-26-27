"""A kinematic stand-in for three Nav2 robots, to run ros2_executor.Controller offline.

Each robot turns in place toward its edge when the heading error exceeds 0.15 rad
(rotate_min_angle_rad), then drives straight; linear speed follows the speed limit (Nav2's
SpeedLimit scales the linear speed only). Speeds and turn rates can be scaled per robot to
check that a result does not hang on one timing (scenario H search, tests).
"""

from __future__ import annotations

import math
import random

from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Scenario
from marl_swap.ros2_executor import LOOP_HZ, Controller, Observation

SPEED_MPS = 0.15          # max_speed_mps
TURN_RADPS = 0.5          # max_turn_rate_radps
ROTATE_MIN_RAD = 0.15


class KinematicWorld:
    def __init__(self, grid: ArenaGrid, scenario: Scenario, speed: dict | None = None,
                 turn: dict | None = None, stop_short: dict | None = None):
        self.grid = grid
        self.pose = {n: grid.to_map(grid.center(c)) for n, c in scenario.starts.items()}
        self.heading = {n: math.radians(scenario.yaw_deg.get(n, 0)) + grid.meta.theta for n in scenario.starts}
        self.goal = {n: None for n in scenario.starts}
        self.limit = {n: 1.0 for n in scenario.starts}
        self.speed = {n: SPEED_MPS * (speed or {}).get(n, 1.0) for n in scenario.starts}
        self.turn = {n: TURN_RADPS * (turn or {}).get(n, 1.0) for n in scenario.starts}
        self.stop_short = stop_short or {}       # robot -> metres it stops before the target
        self.nav = {n: None for n in scenario.starts}
        self.linear = {n: 0.0 for n in scenario.starts}
        self.angular = {n: 0.0 for n in scenario.starts}
        self.tf_age = 0.0
        self.stopped = False

    def apply(self, commands) -> None:
        for c in commands:
            if c.kind == "follow":
                self.goal[c.robot] = self.grid.to_map(self.grid.center(c.move.target))
            elif c.kind == "speed_limit":
                self.limit[c.robot] = 1.0 if not c.percent else c.percent / 100
            elif c.kind == "cancel_all":
                self.goal = {n: None for n in self.goal}
                self.stopped = True

    def advance(self, dt: float) -> None:
        for n, goal in self.goal.items():
            self.linear[n] = self.angular[n] = 0.0
            if goal is None:
                continue
            x, y = self.pose[n]
            remaining = math.dist((x, y), goal) - self.stop_short.get(n, 0.0)
            if remaining <= 1e-9:
                self.goal[n], self.nav[n] = None, "succeeded"
                continue
            bearing = math.atan2(goal[1] - y, goal[0] - x)
            error = math.remainder(bearing - self.heading[n], math.tau)
            if abs(error) > ROTATE_MIN_RAD:
                turn = math.copysign(min(abs(error), self.turn[n] * dt), error)
                self.heading[n] += turn
                self.angular[n] = turn / dt
                continue
            self.heading[n] = bearing
            step = min(remaining, self.speed[n] * self.limit[n] * dt)
            self.pose[n] = (x + math.cos(bearing) * step, y + math.sin(bearing) * step)
            self.linear[n] = step / dt
            if step >= remaining - 1e-12:
                self.goal[n], self.nav[n] = None, "succeeded"

    def observe(self) -> dict[str, Observation]:
        out = {}
        for n, xy in self.pose.items():
            nav, self.nav[n] = self.nav[n], None
            out[n] = Observation(pose_xy=xy, pose_age=self.tf_age, odom_age=0.0, truth_xy=xy,
                                 truth_yaw=self.heading[n], linear=self.linear[n],
                                 angular=self.angular[n], nav=nav)
        return out


def simulate(controller: Controller, world: KinematicWorld, limit_s: float = 900.0, poke=None) -> Controller:
    """Run the controller at LOOP_HZ against the world until it finishes."""
    dt, t = 1.0 / LOOP_HZ, 100.0
    while not controller.done and t < 100.0 + limit_s:
        if poke:
            poke(t - 100.0, world)
        world.apply(controller.step(t, world.observe()))
        world.advance(dt)
        t += dt
    return controller


def timing_variants(names, runs: int, seed: int) -> list[tuple[dict, dict]]:
    """Nominal timing first, then per-robot speed x0.8-1.2 and turn rate x0.5-1.0."""
    rng = random.Random(seed)
    out = [({}, {})]
    while len(out) < runs:
        out.append(({n: rng.uniform(0.8, 1.2) for n in names}, {n: rng.uniform(0.5, 1.0) for n in names}))
    return out
