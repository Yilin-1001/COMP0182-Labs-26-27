"""Map selection, real reference poses and a no-motion preview in the official frame."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from marl_swap.grid_builder import _read_map
from marl_swap.manual_swap import Estimate, live_scenario, matches_arena, prepare_preview, run_manual
from marl_swap.real_maps import MAPS, planning_grid
from marl_swap.real_run import options, launch_args


def test_map_selection(monkeypatch):
    args = ["--domain", "116", "--robots", "tb_a", "tb_b"]
    monkeypatch.delenv("REAL_MAP", raising=False)
    assert options(args).map == "custom"
    monkeypatch.setenv("REAL_MAP", "official")
    for stage in ("localise", "rviz"):
        assert f"map_file:={MAPS['official']}" in launch_args(options(args), stage)
        assert f"map_file:={MAPS['custom']}" in launch_args(options(args + ["--map", "custom"]), stage)
    monkeypatch.setenv("REAL_MAP", "typo")
    with pytest.raises(SystemExit):
        options(args)
    with pytest.raises(ValueError, match="preview only"):
        run_manual([], "rule", None, None, map_name="official")


@pytest.mark.parametrize("name", MAPS)
def test_live_map_is_specific_to_selection(name):
    spec = _read_map(MAPS[name])
    pixels = spec["image"][::-1]
    x, y = spec["origin"]
    origin = SimpleNamespace(position=SimpleNamespace(x=x, y=y),
                             orientation=SimpleNamespace(w=1, x=0, y=0, z=0))
    info = SimpleNamespace(width=pixels.shape[1], height=pixels.shape[0],
                           resolution=spec["resolution"], origin=origin)
    msg = SimpleNamespace(header=SimpleNamespace(frame_id="map"), info=info,
                          data=np.where(pixels == 0, 100, np.where(pixels == 205, -1 if name == "custom" else 0, 0)).ravel())
    assert matches_arena(msg, name)
    assert not matches_arena(msg, "official" if name == "custom" else "custom")
    msg.data[0] = 100
    assert not matches_arena(msg, name)


def test_official_swap_from_lab9_reference_poses():
    grid = planning_grid("official")
    assert min(grid.edge_clearance_m.values()) >= 0.17
    assert grid.meta.map_sha256 == _read_map(MAPS["official"])["sha256"]
    assert grid is not planning_grid("custom")
    poses = {"A": ((0.236, -0.035), 2.907), "B": ((-1.351, 1.972), -0.105)}
    estimates = {n: Estimate(xy, yaw, 0, 0, 0, (0.001, 0.001, 0.001), True)
                 for n, (xy, yaw) in poses.items()}
    scenario = live_scenario(grid, estimates)
    _, info, preview = prepare_preview(grid, scenario, "cbs_adg")
    assert info["nominal_valid"]
    for n, target in (("A", "B"), ("B", "A")):
        path = preview["waypoints_m"][n]
        assert math.dist(path[0], poses[n][0]) <= 0.06
        assert math.dist(path[-1], poses[target][0]) <= 0.06
        for point, cell in zip(path, preview["cells"][n], strict=True):
            assert grid.cell_of(grid.from_map(point)) == cell
