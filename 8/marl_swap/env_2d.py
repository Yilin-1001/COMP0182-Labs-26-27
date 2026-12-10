"""Fixed-tick 3-robot 2D environment on top of ExecutorCore (SPEC §4.2 item 6, §4.5, §5.4).

One tick is one logical step. Within a tick the robots move in phases:

1. every robot in transit (and not stalled) runs to the end of its edge, all at the same
   fraction of their edges (Lab 8's synchronous model), or to its delay point;
2. arrivals are confirmed, then the executor releases deferred followers whose leaders
   are clear; those run in a further phase of the same tick, and so on.

So without delays a batch, ordered pairs included, completes in one tick (nominal steps =
executed steps). A delay (SPEC §3.2) is armed at its trigger step and fires on the
robot's first move that starts at or after it (on `edge` only, if given): the robot stops at
`progress` (default 0.5)
on that edge and stays there, occupying its remaining sweep, for delta_k extra ticks.

Online policies call step(joint); the CBS + ADG runner calls submit(batch) and tick().
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from marl_swap.eventlog import EventLog
from marl_swap.executor_core import BatchResult, ExecutorCore
from marl_swap.geometry import sync_min_distance
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, Cell, DelayEvent, Move, RobotState, Scenario, Status

MAX_TICKS = 120
NO_PROGRESS_TICKS = 20
DEFAULT_DELAY_PROGRESS = 0.5
STEP_COST = 0.1
SUCCESS_REWARD = 20.0
GAMMA = 0.99


@dataclass
class _Delay:
    event: DelayEvent
    fired_at: int | None = None
    stall_left: int = 0
    done: bool = False


@dataclass
class StepInfo:
    arrived: list[str] = field(default_factory=list)
    failure: str | None = None
    progressed: bool = False


class Env2D:
    def __init__(self, grid: ArenaGrid, scenario: Scenario, use_delays: bool = True,
                 max_ticks: int = MAX_TICKS, no_progress_ticks: int = NO_PROGRESS_TICKS,
                 shaping: bool = True, gamma: float = GAMMA):
        self.grid, self.scenario, self.use_delays = grid, scenario, use_delays
        self.max_ticks, self.no_progress_ticks = max_ticks, no_progress_ticks
        self.shaping, self.gamma = shaping, gamma
        self.require_parked = False
        self.reset()

    # ------------------------------------------------------------------ episode
    def reset(self) -> dict[str, RobotState]:
        self.t = 0
        self._log = EventLog(meta={"scenario": self.scenario.id, "variant":
                                   "delay" if self.use_delays and self.scenario.delays else "no_delay"})
        robots = {n: RobotState(n, tuple(c), tuple(self.scenario.goals[n]),
                                pose_xy=self.grid.center(tuple(c)))
                  for n, c in sorted(self.scenario.starts.items())}
        self.core = ExecutorCore(self.grid, robots, self._log, clock=lambda: float(self.t))
        self.delays = [_Delay(e) for e in self.scenario.delays] if self.use_delays else []
        self.idle_ticks = 0
        self.min_sep_m = self._closest()
        self.violations = 0
        self.final_arrival: dict[str, int | None] = {
            n: (0 if s.cell == s.goal else None) for n, s in robots.items()}
        self.done, self.failure = False, None
        return self.states

    @property
    def states(self) -> dict[str, RobotState]:
        return self.core.robots

    @property
    def log(self) -> EventLog:
        return self._log

    # ------------------------------------------------------------------ control
    def submit(self, batch: dict[str, Move]) -> BatchResult:
        return self.core.submit(batch)

    def step(self, joint: dict[str, Action]) -> tuple[dict[str, RobotState], float, bool, bool]:
        """Submit the idle robots' moves of a joint action, run one tick.
        Returns (states, reward, terminal, truncated)."""
        phi = self._potential()
        batch = {n: Move(s.cell, joint[n].apply(s.cell)) for n, s in self.states.items()
                 if s.status is Status.IDLE and joint[n] is not Action.WAIT}
        for name, state in self.states.items():   # wait_i of the observation (SPEC §5.2); submit resets it
            if state.status is Status.IDLE and joint[name] is Action.WAIT:
                state.wait_steps += 1
        if batch:
            result = self.submit(batch)
            if not result.accepted:
                raise ValueError(f"joint action outside A_valid: {result.reason}")
        info = self.tick()
        terminal = info.failure is None and self.done
        truncated = self.done and not terminal
        not_home = sum(s.cell != s.goal or s.status is not Status.IDLE and s.status is not Status.PARKED
                       for s in self.states.values())
        reward = -STEP_COST * not_home + (SUCCESS_REWARD if terminal else 0.0)
        if self.shaping:
            reward += self.gamma * (0.0 if terminal else self._potential()) - phi
        return self.states, reward, terminal, truncated

    def tick(self) -> StepInfo:
        """Advance one logical step; see the module docstring."""
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        info = StepInfo()
        before = {n: (s.cell, s.status, s.progress) for n, s in self.states.items()}
        stalled = set()
        for d in self.delays:
            if d.fired_at is not None and not d.done and d.stall_left > 0:
                d.stall_left -= 1
                if d.stall_left > 0:
                    stalled.add(d.event.robot)
        moving = [n for n, s in self.states.items() if s.status is Status.IN_TRANSIT and n not in stalled]
        for name in self.core.releasable():          # a leader may have cleared while stalled
            self.core.start(name)
            moving.append(name)
        while moving:
            self._run_phase(moving, info)
            moving = []
            for name in self.core.releasable():
                self.core.start(name)
                moving.append(name)
        self.t += 1
        info.progressed = any((s.cell, s.status, s.progress) != before[n] for n, s in self.states.items())
        self.idle_ticks = 0 if info.progressed else self.idle_ticks + 1
        home = (Status.PARKED,) if self.require_parked else (Status.IDLE, Status.PARKED)
        if all(s.cell == s.goal and s.status in home for s in self.states.values()):
            self.done = True
        elif self.idle_ticks >= self.no_progress_ticks:
            self.done, self.failure = True, "no_progress"
            self._log.add(float(self.t), "no_progress", None, ticks=self.idle_ticks)
        elif self.t >= self.max_ticks:
            self.done, self.failure = True, "timeout"
            self._log.add(float(self.t), "timeout", None, ticks=self.t)
        if self.done and self.failure is None and self.violations:
            self.failure = "safety_violation"
        info.failure = self.failure
        return info

    def park(self, name: str) -> None:
        """The CBS runner parks a robot after its last planned move."""
        self.states[name].status = Status.PARKED

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict:
        arrivals = self.final_arrival
        success = self.done and self.failure is None
        steps = [v for v in arrivals.values() if v is not None]
        return {
            "success": success, "failure": self.failure, "ticks": self.t,
            "makespan_exec": max(steps) if success else None,
            "soc_exec": sum(steps) if success else None,
            "min_sep_m": round(self.min_sep_m, 6), "violations": self.violations,
            "blocks": len(self._log.of_type("block")),
            "delays_fired": sum(d.fired_at is not None for d in self.delays),
        }

    # ------------------------------------------------------------------ internals
    def _run_phase(self, movers: list[str], info: StepInfo) -> None:
        start = {n: self._position(n) for n in self.states}
        end = dict(start)
        stops: dict[str, float] = {}
        for name in movers:
            state = self.states[name]
            a, b = self.grid.center(state.committed.source), self.grid.center(state.committed.target)
            delay = self._fire_delay(name)
            stop = 1.0 if delay is None else max(state.progress, delay)
            stops[name] = stop
            end[name] = (a[0] + stop * (b[0] - a[0]), a[1] + stop * (b[1] - a[1]))
        for p, q in itertools.combinations(sorted(self.states), 2):
            distance = sync_min_distance(start[p], end[p], start[q], end[q])
            self.min_sep_m = min(self.min_sep_m, distance)
            if distance < self.grid.meta.min_sep - 1e-9:
                self.violations += 1
                self._log.add(float(self.t), "violation", p, other=q, distance_m=round(distance, 6))
        for name in movers:
            self.core.update_pose(name, end[name], float(self.t))
            if stops[name] >= 1.0:
                self.core.mark_arrived(name)
                info.arrived.append(name)
                self._finish_delay(name)
                state = self.states[name]
                self.final_arrival[name] = self.t + 1 if state.cell == state.goal else None

    def _fire_delay(self, name: str) -> float | None:
        """Progress at which this move stalls, if a delay fires on it now."""
        state = self.states[name]
        for d in self.delays:
            if d.event.robot != name or d.done:
                continue
            if d.fired_at is not None:
                return None if d.stall_left <= 0 else d.event.progress or DEFAULT_DELAY_PROGRESS
            edge = d.event.edge
            if edge is not None and (state.committed.source, state.committed.target) != edge:
                continue
            if self.t >= d.event.trigger_step and state.progress == 0.0:
                d.fired_at, d.stall_left = self.t, d.event.delta_k
                p = d.event.progress if d.event.progress is not None else DEFAULT_DELAY_PROGRESS
                self._log.add(float(self.t), "delay_on", name, delta_k=d.event.delta_k, progress=p,
                              edge=[list(state.committed.source), list(state.committed.target)])
                return p
        return None

    def _finish_delay(self, name: str) -> None:
        for d in self.delays:
            if d.event.robot == name and d.fired_at is not None and not d.done:
                d.done = True
                self._log.add(float(self.t), "delay_off", name, ticks=self.t - d.fired_at + 1)

    def _position(self, name: str) -> tuple[float, float]:
        state = self.states[name]
        return state.pose_xy if state.status is Status.IN_TRANSIT else self.grid.center(state.cell)

    def _closest(self) -> float:
        return min((math.dist(self._position(a), self._position(b))
                    for a, b in itertools.combinations(sorted(self.states), 2)), default=math.inf)

    def _potential(self) -> float:
        """Φ(s) = -0.1 Σ d(u_i, g_i); a moving robot's u_i is its edge's source (SPEC §5.4)."""
        return -STEP_COST * sum(self.grid.dist(s.cell, s.goal) for s in self.states.values())


def scenario_from_cells(id_: str, starts: dict[str, Cell], goals: dict[str, Cell],
                        delays: list[DelayEvent] | None = None) -> Scenario:
    return Scenario(id_, "test", 0, {n: tuple(c) for n, c in starts.items()},
                    {n: tuple(c) for n, c in goals.items()}, {n: 0 for n in starts}, delays or [])
