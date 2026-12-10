"""PLAN step 4: frozen datasets, scenario H, witnesses and the training sampler."""

import json
from collections import Counter
from functools import lru_cache

import pytest

from marl_swap import benchmark as bm
from marl_swap.env_2d import Env2D, scenario_from_cells
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.model import DelayEvent, Move, Scenario
from marl_swap.tests.support import open_grid
from marl_swap.validity import plan_violation

FILES = [bm.subset_path(s) for s in bm.SUBSETS] + [bm.subset_path(f"VAL-{s}") for s in bm.SUBSETS]


@lru_cache(maxsize=1)
def grid():
    return ArenaGrid.load(DEFAULT_OUT)


def _dumps(scenarios):
    return json.dumps([s.to_dict() for s in scenarios])


# ----------------------------------------------------------------- generation rules
@pytest.mark.parametrize("subset", ["S1", "S2", "S3", "VAL-S2"])
def test_same_seed_gives_the_same_bytes(subset):
    first = bm.generate_subset(grid(), subset, 20, 5)
    assert _dumps(first) == _dumps(bm.generate_subset(grid(), subset, 20, 5))
    assert _dumps(first) != _dumps(bm.generate_subset(grid(), subset, 20, 6))


@pytest.mark.parametrize("kind", ["S1", "S2", "S3", "H"])
def test_tasks_follow_spec_3_1(kind):
    g = grid()
    for s in bm.generate_subset(g, kind, 40, 11):
        starts, goals = s.starts, s.goals
        assert bm.spread(g, starts.values()) and bm.spread(g, goals.values())
        assert set(s.yaw_deg.values()) <= set(bm.YAWS)
        movers = {n for n in bm.NAMES if starts[n] != goals[n]}
        if kind == "H":
            for n, (a, b) in bm.H_ROOMS.items():
                assert starts[n] in g.rooms[a] and goals[n] in g.rooms[b]
        else:
            assert sorted(goals.values()) == sorted(starts.values()) and movers   # a permutation, not identity
        if kind == "S1":
            assert len(movers) == 2
        if kind in ("S2", "S3"):
            assert goals == {"A": starts["B"], "B": starts["C"], "C": starts["A"]}
        if kind == "S3":
            rooms = [next(r for r, cells in g.rooms.items() if starts[n] in cells) for n in bm.NAMES]
            assert len(set(rooms)) == 3
        assert 1 <= len(s.delays) <= 2 and len({d.robot for d in s.delays}) == len(s.delays)
        for d in s.delays:
            assert d.robot in movers and bm.DELAY_STEPS[0] <= d.trigger_step <= bm.DELAY_STEPS[1]
            assert d.delta_k in bm.DELTA_K


def test_task_key_ignores_robot_names():
    a = bm.task_key({"A": (1, 1), "B": (5, 5)}, {"A": (5, 5), "B": (1, 1)})
    assert a == bm.task_key({"A": (5, 5), "B": (1, 1)}, {"A": (1, 1), "B": (5, 5)})
    assert a != bm.task_key({"A": (1, 1), "B": (5, 5)}, {"A": (1, 1), "B": (5, 5)})


def test_training_sampler_mixes_kinds_and_skips_frozen_tasks():
    g = grid()
    first = bm.TrainingSampler(g, set(), seed=3)
    drawn = [first.sample() for _ in range(400)]
    kinds = Counter(s.subset for s in drawn)
    assert set(kinds) == {"TRAIN-S1", "TRAIN-S2", "TRAIN-S3", "TRAIN-H"}
    assert 20 <= kinds["TRAIN-H"] <= 70                                 # about 10 %
    assert 140 <= sum(bool(s.delays) for s in drawn) <= 260             # about half
    excluded = {bm.task_key(s.starts, s.goals) for s in drawn[:100]}
    again = bm.TrainingSampler(g, excluded, seed=3)
    assert not any(bm.task_key(s.starts, s.goals) in excluded for s in (again.sample() for _ in range(400)))


def test_delay_bound_to_an_edge_fires_only_there():
    delay = DelayEvent("A", 0, 3, 0.5, ((2, 0), (3, 0)))
    env = Env2D(open_grid(8, 4), scenario_from_cells("e", {"A": (0, 0), "B": (7, 3), "C": (0, 3)},
                                                     {"A": (4, 0), "B": (7, 3), "C": (0, 3)}, [delay]))
    for x in range(4):
        assert env.submit({"A": Move((x, 0), (x + 1, 0))}).accepted
        while env.states["A"].committed is not None:
            env.tick()
    fired = env.log.of_type("delay_on")
    assert len(fired) == 1 and fired[0]["data"]["edge"] == [[2, 0], [3, 0]]
    assert env.t == 4 + 3


def test_prioritized_plan_passes_the_validator():
    g = grid()
    starts, goals = {"A": (6, 18), "B": (6, 4), "C": (18, 18)}, {"A": (6, 4), "B": (6, 18), "C": (18, 4)}
    paths = bm.prioritized_plan(g, starts, goals)
    assert paths is not None and plan_violation(g, paths) is None
    assert all(paths[n][0] == starts[n] and paths[n][-1] == goals[n] for n in starts)


# ----------------------------------------------------------------- frozen files
@lru_cache(maxsize=1)
def frozen():
    return {path.name: (json.loads(path.read_text()), bm.load_subset(path)) for path in FILES}


def test_frozen_sets_have_their_sizes_map_and_unique_tasks():
    keys = set()
    for name, (data, scenarios) in frozen().items():
        assert data["map_sha256"] == grid().meta.map_sha256
        assert len(scenarios) == (bm.TEST_COUNT if name.startswith("test") else bm.VAL_COUNT)
        assert len({s.id for s in scenarios}) == len(scenarios)
        for s in scenarios:
            assert bm.spread(grid(), s.starts.values())
            key = bm.task_key(s.starts, s.goals)
            assert key not in keys
            keys.add(key)
    h = json.loads((bm.DATA_DIR / "scenario_h.json").read_text())
    s = Scenario.from_dict(h["scenario"])
    assert bm.task_key(s.starts, s.goals) not in keys
    assert bm.frozen_keys() == keys | {bm.task_key(s.starts, s.goals)}


def test_frozen_sets_regenerate_from_their_seeds():
    g, taken = grid(), set()
    order = list(bm.SUBSETS) + [f"VAL-{s}" for s in bm.SUBSETS]
    for subset in order:
        data, scenarios = frozen()[bm.subset_path(subset).name]
        again = bm.generate_subset(g, subset, data["count"], bm.SEEDS[subset], taken)
        assert [s.to_dict() | {"witness": None} for s in again] == \
               [s.to_dict() | {"witness": None} for s in scenarios]
        taken.update(bm.task_key(s.starts, s.goals) for s in again)


def test_every_witness_passes_the_validator():
    for name, (data, scenarios) in frozen().items():
        sources = Counter(s.witness["source"] for s in scenarios)
        assert dict(sorted(sources.items())) == data["witness_sources"]
        for s in scenarios:
            assert s.witness["cbs_10k"] in ("solved", "exhausted", "infeasible")
            if s.witness["source"] != "unknown":
                assert bm.check_witness(grid(), s), s.id


def test_scenario_h_prevalidation_holds_on_the_frozen_data():
    g = grid()
    h = json.loads((bm.DATA_DIR / "scenario_h.json").read_text())
    assert h["map_sha256"] == g.meta.map_sha256
    s = Scenario.from_dict(h["scenario"])
    for n, (a, b) in bm.H_ROOMS.items():
        assert s.starts[n] in g.rooms[a] and s.goals[n] in g.rooms[b]
    (delay,) = s.delays
    doors = g.doorways["B1"] | g.doorways["F1"]
    assert delay.robot == "A" and delay.edge is not None and set(delay.edge) & doors
    paths = {n: [tuple(c) for c in p] for n, p in h["reference"]["paths"].items()}
    ref = bm.plan_following_run(g, s, paths)
    assert bm.h_accepts(ref, delay.edge)
    assert (ref["window"], ref["b_blocked"], ref["c_edges"]) == \
           (h["reference"]["window"], h["reference"]["b_blocked"], h["reference"]["c_edges"])
