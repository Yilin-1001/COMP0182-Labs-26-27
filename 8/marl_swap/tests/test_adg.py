"""Step 2: the action dependency graph for CBS plans (SPEC §4.3)."""

import json
from functools import lru_cache
from pathlib import Path

import pytest

from marl_swap.adg import Adg, AdgCycle, AdgNode, plan_moves
from marl_swap.grid_builder import build_grid
from marl_swap.model import Move, Status
from marl_swap.tests.support import AsyncRun, open_grid, states_at
from marl_swap.validity import plan_violation

GRID = open_grid(12, 12)
FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
WITNESS = FIXTURES / "arena_real_legacy_46_step_witness.json"
LEGACY_MAP = FIXTURES / "legacy_arena_real_2bfdb6a" / "arena_real.yaml"


def _edges(adg):
    return {((a.robot, a.index), (b.robot, b.index)) for a, b in adg.edges if a.robot != b.robot}


def test_moves_drop_waits_and_keep_steps():
    moves = plan_moves({"A": [(0, 0), (0, 0), (1, 0), (1, 0), (1, 1)]})["A"]
    assert [(n.index, n.step, n.move) for n in moves] == [
        (0, 2, Move((0, 0), (1, 0))), (1, 4, Move((1, 0), (1, 1)))]


def test_following_in_a_corridor():
    """A leads along row 0 and B follows three cells behind: synchronously valid, but
    each of B's moves must wait for A to leave the cells near B's segment."""
    paths = {"A": [(3, 0), (4, 0), (5, 0), (6, 0)], "B": [(0, 0), (1, 0), (2, 0), (3, 0)]}
    assert plan_violation(GRID, paths) is None
    adg = Adg.from_paths(GRID, paths)
    assert _edges(adg) == {
        (("A", 0), ("B", 0)),                                # same step: A first
        (("A", 0), ("B", 1)), (("A", 1), ("B", 1)),          # (3,0), (4,0) near B's 2nd move
        (("A", 0), ("B", 2)), (("A", 1), ("B", 2)), (("A", 2), ("B", 2)),
    }
    assert [(n.robot, n.index) for n in adg.ready(set())] == [("A", 0)]
    # dispatched together, the executor orders the same-step pair within one tick
    assert [(n.robot, n.index) for n in adg.dispatchable(set(), {"A", "B"})] == [("A", 0), ("B", 0)]
    assert adg.dispatchable(set(), {"B"}) == []              # A is not starting: B waits
    a0, b0 = adg.by_robot["A"][0], adg.by_robot["B"][0]
    assert [(n.robot, n.index) for n in adg.dispatchable({a0, b0}, {"A", "B"})] == [("A", 1), ("B", 1)]
    assert adg.dispatchable({a0, b0}, {"B"}) == []           # A still moving: B waits


def test_crossing_waits_for_the_first_robot_to_clear():
    """A crosses row 5 from west to east; B comes down column 5 after A has passed."""
    a_path = [(x, 5) for x in range(1, 10)]
    b_path = [(5, 9)] * 7 + [(5, 9), (5, 8), (5, 7), (5, 6), (5, 5), (5, 4)]
    paths = {"A": a_path, "B": b_path}
    assert plan_violation(GRID, paths) is None
    adg = Adg.from_paths(GRID, paths)
    b_enters_row = next(n for n in adg.by_robot["B"] if n.move.target == (5, 5))
    leaders = {p for p in adg.predecessors[b_enters_row] if p.robot == "A"}
    assert {n.move.source for n in leaders} == {(3, 5), (4, 5), (5, 5), (6, 5), (7, 5)}
    a_nodes, b_before = adg.by_robot["A"], set(adg.by_robot["B"][:3])
    assert b_enters_row not in adg.ready(set(a_nodes[:6]) | b_before)   # A still at (7,5)
    assert b_enters_row in adg.ready(set(a_nodes[:7]) | b_before)


def test_parked_goal_is_respected_by_the_plan_check():
    ok = {"A": [(2, 2), (3, 2)], "B": [(7, 2), (7, 2), (7, 3), (7, 4)]}
    bad = {"A": [(2, 2), (3, 2)], "B": [(7, 2), (7, 2), (6, 2), (5, 2)]}
    assert plan_violation(GRID, ok) is None
    assert plan_violation(GRID, bad) is not None


def test_cycle_is_rejected():
    a = AdgNode("A", 0, 1, Move((0, 0), (1, 0)))
    b = AdgNode("B", 0, 1, Move((5, 0), (4, 0)))
    c = AdgNode("C", 0, 1, Move((9, 0), (8, 0)))
    with pytest.raises(AdgCycle):
        Adg([a, b, c], {(a, b), (b, c), (c, a)})
    assert Adg([a, b, c], {(a, b), (b, c)}).ready(set()) == [a]


@lru_cache(maxsize=None)
def _witness():
    data = json.loads(WITNESS.read_text())
    grid = build_grid(LEGACY_MAP)
    return grid, data, {n: [tuple(c) for c in p] for n, p in data["paths"].items()}


def test_witness_plan_is_valid_on_the_legacy_96_cell_grid():
    grid, data, paths = _witness()
    assert len(grid.cells) == 96
    assert grid.meta.map_sha256 == data["pgm_sha256"]
    assert {n: p[0] for n, p in paths.items()} == {n: tuple(c) for n, c in data["starts"].items()}
    assert {n: p[-1] for n, p in paths.items()} == {n: tuple(c) for n, c in data["goals"].items()}
    assert max(len(p) for p in paths.values()) - 1 == int(data["makespan"]) == 46
    assert plan_violation(grid, paths) is None
    adg = Adg.from_paths(grid, paths)                   # acyclic, or AdgCycle is raised
    assert len(adg.nodes) == sum(len(m) for m in plan_moves(paths).values())


def _dispatch(grid, paths, seed, ticks=2000):
    """CBS execution: every tick, submit the ADG's ready moves of idle robots as one batch."""
    adg = Adg.from_paths(grid, paths)
    run = AsyncRun(grid, states_at(grid, {n: p[0] for n, p in paths.items()},
                                   {n: p[-1] for n, p in paths.items()}), seed)
    robots, done, running = run.core.robots, set(), {}
    for _ in range(ticks):
        batch = {n.robot: n for n in adg.ready(done)
                 if n.robot not in running and robots[n.robot].status is Status.IDLE}
        if batch:
            result = run.core.submit({r: n.move for r, n in batch.items()})
            assert result.accepted, result.reason                 # no ADG/executor mismatch
            running.update(batch)
        for name in run.tick():
            done.add(running.pop(name))
            if not any(n not in done for n in adg.by_robot[name]):
                robots[name].status = Status.PARKED
        if adg.finished(done):
            return run
    raise AssertionError("plan did not finish")


@pytest.mark.parametrize("seed", range(5))
def test_witness_runs_asynchronously_without_mismatch_or_violation(seed):
    grid, _, paths = _witness()
    run = _dispatch(grid, paths, seed)
    assert {n: s.cell for n, s in run.core.robots.items()} == {n: p[-1] for n, p in paths.items()}
    assert run.closest >= grid.meta.min_sep - 1e-9
    assert not run.log.of_type("block")


@pytest.mark.parametrize("seed", range(3))
def test_corridor_and_crossing_run_asynchronously(seed):
    paths = {"A": [(x, 5) for x in range(1, 10)],
             "B": [(5, 9)] * 8 + [(5, 8), (5, 7), (5, 6), (5, 5), (5, 4)],
             "C": [(0, 1), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5)]}
    assert plan_violation(GRID, paths) is None
    run = _dispatch(GRID, paths, seed)
    assert run.closest >= GRID.meta.min_sep - 1e-9
