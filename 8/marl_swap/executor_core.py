"""The shared asynchronous executor (SPEC §4.2, PLAN §3.5). No time source and no ROS here.

The 2D simulator and the ROS 2 node use it the same way: feed poses (update_pose),
submit batches of moves (submit), confirm arrivals (mark_arrived), start the deferred
robots it releases (releasable / start), and read separations for monitoring.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Literal

from marl_swap.eventlog import EventLog
from marl_swap.geometry import EPS, point_segment_distance, segment_segment_distance
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Move, RobotState, Status
from marl_swap.validity import Violation, nominal_check, remaining_sweep

PairOrder = Literal["parallel", "first_then_second", "second_then_first"]


@dataclass(frozen=True)
class PairDistance:
    robots: tuple[str, str]
    distance_m: float


@dataclass
class BatchResult:
    accepted: bool
    start_now: list[str] = field(default_factory=list)
    deferred: dict[str, list[str]] = field(default_factory=dict)  # follower -> leaders
    reason: str = ""


class NoSafeOrder(RuntimeError):
    """Two synchronously valid moves have no unique asynchronous order (SPEC §4.2 item 2)."""


def _xy(cell, cell_m):
    return ((cell[0] + 0.5) * cell_m, (cell[1] + 0.5) * cell_m)


def classify_pair(first: Move, second: Move, cell_m: float = 0.15, min_sep: float = 0.34) -> PairOrder:
    """Both moves already pass the synchronous check (nominal_check).

    parallel: their sweeps keep min_sep at any mix of progress. Otherwise one must finish
    before the other starts: first_then_second needs the second's start clear of the first's
    sweep and the first's end clear of the second's sweep. Raises NoSafeOrder if neither or
    both orders work (the enumeration in the tests shows this never happens on the grid).
    """
    a0, a1 = _xy(first.source, cell_m), _xy(first.target, cell_m)
    b0, b1 = _xy(second.source, cell_m), _xy(second.target, cell_m)
    limit = min_sep - EPS
    if segment_segment_distance(a0, a1, b0, b1) >= limit:
        return "parallel"
    first_ok = point_segment_distance(b0, a0, a1) >= limit and point_segment_distance(a1, b0, b1) >= limit
    second_ok = point_segment_distance(a0, b0, b1) >= limit and point_segment_distance(b1, a0, a1) >= limit
    if first_ok and not second_ok:
        return "first_then_second"
    if second_ok and not first_ok:
        return "second_then_first"
    raise NoSafeOrder(f"{first} and {second}: {'both' if first_ok else 'no'} orders are safe")


class ExecutorCore:
    def __init__(self, grid: ArenaGrid, robots: dict[str, RobotState], log: EventLog,
                 clock=lambda: 0.0, margin_m: float = 0.0):
        self.grid, self.robots, self.log = grid, robots, log
        self.clock = clock                       # only used to stamp log events
        self.leaders: dict[str, set[str]] = {}   # deferred follower -> robots it waits for
        self.min_sep = grid.meta.min_sep
        # checks against measured poses (remaining sweeps, release) keep min_sep + margin_m:
        # 0 in 2D; the ROS executor adds a localisation margin (SPEC §4.2 item 4)
        self.measured_sep = self.min_sep + margin_m

    # ----------------------------------------------------------------- inputs
    def update_pose(self, name: str, xy: tuple[float, float], stamp: float) -> None:
        state = self.robots[name]
        state.pose_xy, state.pose_stamp = (float(xy[0]), float(xy[1])), float(stamp)
        if state.status is Status.IN_TRANSIT and state.committed is not None:
            a = self.grid.center(state.committed.source)
            b = self.grid.center(state.committed.target)
            length2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
            t = ((xy[0] - a[0]) * (b[0] - a[0]) + (xy[1] - a[1]) * (b[1] - a[1])) / length2
            state.progress = min(1.0, max(0.0, t))

    def submit(self, batch: dict[str, "Move"]) -> BatchResult:
        """Approve a batch atomically. Waits in the batch are ignored (the robot stays idle)."""
        moves = {n: m for n, m in sorted(batch.items()) if not m.is_wait}
        for name, move in moves.items():
            state = self.robots[name]
            if state.status is not Status.IDLE or move.source != state.cell:
                return self._reject(f"{name} is {state.status.value} at {state.cell}, cannot start {move}")
        violation = self._check(moves)
        if violation is not None:
            return self._reject(f"{violation.kind} {violation.robots}: {violation.detail}", violation)

        leaders: dict[str, set[str]] = {n: set() for n in moves}
        for a, b in itertools.combinations(moves, 2):
            order = classify_pair(moves[a], moves[b], self.grid.meta.cell_m, self.min_sep)
            if order == "first_then_second":
                leaders[b].add(a)
            elif order == "second_then_first":
                leaders[a].add(b)
        result = BatchResult(True)
        t = self.clock()
        for name, move in moves.items():
            state = self.robots[name]
            state.committed, state.progress, state.wait_steps = move, 0.0, 0
            self.log.add(t, "submit", name, source=list(move.source), target=list(move.target))
            if leaders[name]:
                state.status = Status.DEFERRED
                self.leaders[name] = leaders[name]
                result.deferred[name] = sorted(leaders[name])
                self.log.add(t, "defer", name, leaders=sorted(leaders[name]))
            else:
                state.status = Status.IN_TRANSIT
                result.start_now.append(name)
                self.log.add(t, "start", name)
        return result

    def mark_arrived(self, name: str, parked: bool = False) -> None:
        state = self.robots[name]
        if state.status is not Status.IN_TRANSIT or state.committed is None:
            raise RuntimeError(f"{name} is not moving")
        state.cell = state.committed.target
        state.pose_xy = self.grid.center(state.cell)
        state.committed, state.progress = None, 0.0
        state.status = Status.PARKED if parked else Status.IDLE
        self.log.add(self.clock(), "arrive", name, cell=list(state.cell))

    # ---------------------------------------------------------------- outputs
    def releasable(self) -> list[str]:
        """Deferred robots whose whole edge keeps min_sep from every leader's pose and
        remaining committed sweep (SPEC §4.2 item 4: a predicted 0.33 m keeps it waiting)."""
        ready = []
        for follower, leaders in sorted(self.leaders.items()):
            move = self.robots[follower].committed
            a, b = self.grid.center(move.source), self.grid.center(move.target)
            if all(self._clear_of(a, b, leader) for leader in leaders):
                ready.append(follower)
        return ready

    def start(self, name: str) -> Move:
        state = self.robots[name]
        if state.status is not Status.DEFERRED or name not in self.leaders:
            raise RuntimeError(f"{name} is not deferred")
        if name not in self.releasable():
            raise RuntimeError(f"{name} is not released yet")
        del self.leaders[name]
        state.status = Status.IN_TRANSIT
        self.log.add(self.clock(), "release", name)
        self.log.add(self.clock(), "start", name)
        return state.committed

    def snapshot(self) -> dict[str, RobotState]:
        return {n: RobotState.from_dict(s.to_dict()) for n, s in self.robots.items()}

    def separation_status(self) -> list[PairDistance]:
        return [PairDistance((a, b), math.dist(self.robots[a].pose_xy, self.robots[b].pose_xy))
                for a, b in itertools.combinations(sorted(self.robots), 2)]

    # ---------------------------------------------------------------- helpers
    def _clear_of(self, a, b, leader: str) -> bool:
        p, q = remaining_sweep(self.grid, self.robots[leader])
        return segment_segment_distance(a, b, p, q) >= self.measured_sep - EPS

    def _check(self, moves: dict[str, Move]) -> Violation | None:
        """Nominal check among the new moves and the robots standing still, then every new
        move against each moving robot's remaining sweep."""
        still = [n for n, s in self.robots.items() if s.status in (Status.IDLE, Status.PARKED)]
        cur = {n: self.robots[n].cell for n in still}
        nxt = {n: moves[n].target if n in moves else self.robots[n].cell for n in still}
        violation = nominal_check(self.grid, cur, nxt)
        if violation is not None:
            return violation
        for name, move in moves.items():
            a, b = self.grid.center(move.source), self.grid.center(move.target)
            for other, state in self.robots.items():
                if other in moves or state.status not in (Status.IN_TRANSIT, Status.DEFERRED):
                    continue
                if move.target == state.committed.target:
                    return Violation("vertex", (name, other), f"{move.target} is {other}'s target")
                if not self._clear_of(a, b, other):
                    return Violation("in_transit", (name, other), "too close to the remaining sweep")
        return None

    def _reject(self, reason: str, violation: Violation | None = None) -> BatchResult:
        robot = violation.robots[0] if violation else None
        self.log.add(self.clock(), "block", robot, reason=reason)
        return BatchResult(False, reason=reason)
