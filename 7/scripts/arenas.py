"""The SIM arenas and their files. ROS-free.

  practice  the lab arena's layout with XY doubled (config/static/arena.json)
  real      the lab arena at its measured size (config/static/arena_real.json)

Pick one with ARENA=practice|real on make sim, make localise and make blind.
"""

import os
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]

ARENAS = {
    "practice": {
        "geometry": LAB / "config/static/arena.json",
        "task": LAB / "config/static/sim_task.yaml",
        "world": LAB / "worlds/arena.world",
        "map": LAB / "maps/arena.yaml",
        "pgm": LAB / "maps/arena.pgm",
    },
    "real": {
        "geometry": LAB / "config/static/arena_real.json",
        "task": LAB / "config/static/sim_task_real.yaml",
        "world": LAB / "worlds/arena_real.world",
        "map": LAB / "maps/arena_real.yaml",
        "pgm": LAB / "maps/arena_real.pgm",
    },
}
DEFAULT = "practice"


def arena_name(value=None):
    """Normalise an arena name; empty means $ARENA, then practice."""
    name = (value or os.environ.get("ARENA", "") or DEFAULT).strip().lower()
    if name not in ARENAS:
        raise ValueError(f"Unknown arena {name!r}; use one of {', '.join(ARENAS)}")
    return name


def arena_files(name=None):
    return dict(ARENAS[arena_name(name)])
