"""Step 2: nominal validity, same-step classification and the valid joint-action set."""

import itertools
import math
import random
from collections import Counter

import pytest

from exercises.conflicts import detect_conflict
from marl_swap.executor_core import NoSafeOrder, classify_pair
from marl_swap.model import Action, Move, Status
from marl_swap.tests.support import AsyncRun, open_grid, states_at
from marl_swap.validity import (
    joint_violation, nominal_check, pad_paths, plan_violation, valid_joint_actions,
)

MIN_SEP = 0.34
GRID = open_grid(12, 12)


def test_same_step_pairs_enumeration():
    """SPEC §4.2 item 2: 1,232 parallel, 72 ordered (36 each way), none ambiguous."""
    origin = (5, 5)
    counts = Counter()
    for dx, dy in itertools.product(range(-4, 5), repeat=2):
        other = (origin[0] + dx, origin[1] + dy)
        for a, b in itertools.product(Action, repeat=2):
            if a is Action.WAIT and b is Action.WAIT:
                continue
            cur = {"A": origin, "B": other}
            nxt = {"A": a.apply(origin), "B": b.apply(other)}
            if nominal_check(GRID, cur, nxt) is not None:
                continue
            try:
                counts[classify_pair(Move(origin, nxt["A"]), Move(other, nxt["B"]))] += 1
            except NoSafeOrder:
                counts["no_safe_order"] += 1
    assert counts == {"parallel": 1232, "first_then_second": 36, "second_then_first": 36}


def _random_walk(rng, start, length):
    path = [start]
    for _ in range(length):
        options = [a for a in Action if GRID.legal(path[-1], a)]
        path.append(rng.choice(options).apply(path[-1]))
    return path


def test_plan_check_agrees_with_lab8_detect_conflict():
    rng = random.Random(182)
    disagreements, conflicts = [], 0
    for _ in range(3000):
        starts = rng.sample(sorted(GRID.cells), 3)
        paths = {n: _random_walk(rng, s, rng.randint(1, 6)) for n, s in zip("ABC", starts)}
        ours = plan_violation(GRID, paths) is None
        lab8 = detect_conflict(paths, step_m=0.15, min_separation_m=MIN_SEP) is None
        conflicts += not lab8
        if ours != lab8:
            disagreements.append(paths)
    assert not disagreements, disagreements[:3]
    assert 300 < conflicts < 2900   # both outcomes are well represented


def test_parked_robot_blocks_later_steps():
    paths = {"A": [(2, 2), (3, 2)], "B": [(6, 2), (6, 2), (5, 2), (4, 2)]}
    assert pad_paths(paths)["A"] == [(2, 2), (3, 2), (3, 2), (3, 2)]
    step, violation = plan_violation(GRID, paths)
    assert step == 1 and violation.kind == "sync_clearance"


def test_nominal_check_kinds():
    assert nominal_check(GRID, {"A": (0, 0)}, {"A": (-1, 0)}).kind == "static"
    assert nominal_check(GRID, {"A": (0, 0), "B": (2, 0)}, {"A": (1, 0), "B": (1, 0)}).kind == "vertex"
    assert nominal_check(GRID, {"A": (0, 0), "B": (1, 0)}, {"A": (1, 0), "B": (0, 0)}).kind == "swap"
    assert nominal_check(GRID, {"A": (0, 0), "B": (3, 0)}, {"A": (1, 0), "B": (3, 0)}).kind == "sync_clearance"
    assert nominal_check(GRID, {"A": (0, 0), "B": (4, 0)}, {"A": (1, 0), "B": (4, 0)}) is None


def test_in_transit_sweep_blocks_new_moves_until_it_is_short_enough():
    """B moves (3,5)->(4,5); A at (0,5) may move east only once B's remaining sweep
    is 0.34 m from A's whole edge (0,5)->(1,5), i.e. B's pose x >= 0.565 m."""
    states = states_at(GRID, {"A": (0, 5), "B": (3, 5)})
    states["B"].status, states["B"].committed = Status.IN_TRANSIT, Move((3, 5), (4, 5))
    y = GRID.center((0, 5))[1]
    for x, allowed in ((0.525, False), (0.555, False), (0.565, True), (0.6, True)):
        states["B"].pose_xy = (x, y)
        joint = {"A": Action.E, "B": Action.E}
        assert (joint_violation(GRID, states, joint) is None) is allowed, x
        assert (joint in valid_joint_actions(GRID, states)) is allowed, x


def test_target_of_a_moving_robot_is_taken():
    states = states_at(GRID, {"A": (2, 5), "B": (6, 5)})
    states["B"].status, states["B"].committed = Status.IN_TRANSIT, Move((6, 5), (5, 5))
    states["B"].pose_xy = GRID.center((5, 5))
    violation = joint_violation(GRID, states, {"A": Action.E, "B": Action.W})
    assert violation is not None


def _random_async_play(seed):
    """Random joint actions from valid_joint_actions (preferring ones that move two or
    more robots, so that ordered pairs occur), executed with random speeds and stalls:
    the executor accepts every one, and the robots never come within 0.34 m."""
    grid, rng = open_grid(6, 6), random.Random(seed)
    while True:
        starts = rng.sample(sorted(grid.cells), 3)
        if all(math.dist(grid.center(a), grid.center(b)) >= MIN_SEP
               for a, b in itertools.combinations(starts, 2)):
            break
    run = AsyncRun(grid, states_at(grid, dict(zip("ABC", starts))), seed)
    robots = run.core.robots
    submitted = 0
    for _ in range(150):
        options = valid_joint_actions(grid, robots)
        forced_wait = {n: (s.committed.action if s.status in (Status.IN_TRANSIT, Status.DEFERRED)
                           else Action.WAIT) for n, s in robots.items()}
        assert forced_wait in options

        def starting(joint):
            return {n: a for n, a in joint.items()
                    if robots[n].status is Status.IDLE and a is not Action.WAIT}
        joint = rng.choice([j for j in options if len(starting(j)) >= 2] or options)
        batch = {n: Move(robots[n].cell, a.apply(robots[n].cell)) for n, a in starting(joint).items()}
        if batch:
            result = run.core.submit(batch)
            assert result.accepted, result.reason
            submitted += len(batch)
        run.tick()
    assert submitted > 50
    assert not run.log.of_type("block")
    assert run.closest >= MIN_SEP - 1e-9
    return len(run.log.of_type("defer"))


@pytest.mark.parametrize("seed", range(6))
def test_random_async_play_is_safe_and_all_wait_is_always_valid(seed):
    _random_async_play(seed)


def test_random_async_play_exercises_ordered_pairs():
    assert sum(_random_async_play(seed) for seed in range(6, 12)) > 10


def test_sweep_sep_adds_the_executor_margin_to_moving_robots():
    """B moves north from (5,5) with its pose 3 cm west of the centre; C's move (7,4)->(7,3)
    passes 0.3625 m from B's remaining sweep: valid at min_sep, not with a 4 cm margin."""
    states = states_at(GRID, {"A": (0, 11), "B": (5, 5), "C": (7, 4)})
    b = states["B"]
    b.status, b.committed = Status.IN_TRANSIT, Move((5, 5), (5, 6))
    centre = GRID.center((5, 5))
    b.pose_xy = (centre[0] - 0.03, centre[1])
    joint = {"A": Action.WAIT, "B": Action.N, "C": Action.S}
    assert joint in valid_joint_actions(GRID, states)
    assert joint not in valid_joint_actions(GRID, states, sweep_sep=MIN_SEP + 0.04)
    assert joint_violation(GRID, states, joint, sweep_sep=MIN_SEP + 0.04).kind == "in_transit"
