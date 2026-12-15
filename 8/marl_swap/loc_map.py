"""Render the real arena's brick layout as a 1 cm occupancy map for AMCL and the costmaps.

Lab 7's map (../7/maps/arena_real.yaml) is rasterised at 5 cm with the rule "a pixel is
occupied if it overlaps a brick", which moves each wall face by up to one pixel. AMCL's
likelihood field then pulls the pose estimate by several centimetres, more than the
2.3 cm margin of the tightest arena_grid edge (docs/SPEC.md §2). The same bricks at
1 cm keep that bias under 1 cm. This is the REAL map, also used for the hardware grid
(real_maps.py). SIM uses the frozen files in maps/sim_arena.

    python3 -m marl_swap.loc_map            # writes maps/arena_real_1cm.{yaml,pgm}
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

LAB8 = Path(__file__).resolve().parents[1]
LAB7 = LAB8.parent / "7"
RESOLUTION_M = 0.01


def _build_arena():
    spec = importlib.util.spec_from_file_location("lab7_build_arena", LAB7 / "scripts" / "build_arena.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(geometry_file: Path, resolution_m: float, image_name: str) -> tuple[str, bytes]:
    build_arena = _build_arena()
    geometry = copy.deepcopy(json.loads(geometry_file.read_text()))
    build_arena.validate(geometry)
    geometry["map"]["resolution_m"] = resolution_m
    notes = {**build_arena.DEFAULT_NOTES, **geometry.get("generated_notes", {})}
    notes["map_yaml"] = (f"generated from Lab 7 config/static/{geometry_file.name} by marl_swap/loc_map.py "
                         f"at {resolution_m:g} m for AMCL, costmaps and the hardware planning grid")
    notes["pgm"] = notes["map_yaml"]
    return build_arena.build_map(geometry, notes, image_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--geometry", type=Path, default=LAB7 / "config" / "static" / "arena_real.json")
    parser.add_argument("--resolution", type=float, default=RESOLUTION_M)
    parser.add_argument("--out", type=Path, default=LAB8 / "maps" / "arena_real_1cm.yaml")
    args = parser.parse_args()
    image = args.out.with_suffix(".pgm")
    map_yaml, pgm = render(args.geometry, args.resolution, image.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(map_yaml)
    image.write_bytes(pgm)
    print(f"wrote {args.out} and {image.name}")


if __name__ == "__main__":
    main()
