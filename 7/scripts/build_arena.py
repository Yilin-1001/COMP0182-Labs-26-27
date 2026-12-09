"""Build a SIM arena's Gazebo world and Nav2 map from its geometry JSON.

  python3 scripts/build_arena.py real              # or: make arena ARENA=real
  python3 scripts/build_arena.py practice --out /tmp/check

The world holds one static box per wall; the map is a trinary PGM in the world frame
(origin yaw 0 even when the arena is rotated). A cell is occupied if its square overlaps
a wall footprint, free if its centre is inside the arena, and unknown otherwise.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arenas import ARENAS, LAB, arena_files, arena_name  # noqa: E402

EPS = 1e-9
WALL_RGBA = "0.32 0.34 0.34 1"
GROUND_RGBA = "0.72 0.57 0.35 1"
DEFAULT_NOTES = {  # the practice arena's original wording
    "world": "Generated from Lab 7 config/static/arena.json; inferred scale, not a physical survey.",
    "map_yaml": "generated from config/static/arena.json. Physical scale is not surveyed",
    "pgm": "Generated from config/static/arena.json; scale unmeasured.",
}


def fmt(*values):
    return " ".join(format(v + 0.0, ".12g") if v else "0" for v in values)


def child(parent, tag, text=None, **attrs):
    item = ET.SubElement(parent, tag, attrs)
    if text is not None:
        item.text = str(text)
    return item


def to_world(geometry, x, y):
    t = geometry["world_from_arena"]
    c, s = math.cos(t["yaw_rad"]), math.sin(t["yaw_rad"])
    return t["translation_m"][0] + c * x - s * y, t["translation_m"][1] + s * x + c * y


def validate(geometry):
    w, h = geometry["arena_size_m"]
    if not (w > 0 and h > 0 and geometry["wall_height_m"] > 0):
        raise ValueError("arena_size_m and wall_height_m must be positive")
    names = set()
    for wall in geometry["walls"]:
        x0, y0, x1, y1 = wall["bounds_m"]
        if not (x0 < x1 and y0 < y1) or x0 < -EPS or y0 < -EPS or x1 > w + EPS or y1 > h + EPS:
            raise ValueError(f"Wall {wall['name']} must be a positive box inside the arena")
        if wall["name"] in names:
            raise ValueError(f"Duplicate wall name {wall['name']}")
        names.add(wall["name"])


def build_world(geometry, note):
    t = geometry["world_from_arena"]
    w, h = geometry["arena_size_m"]
    height = geometry["wall_height_m"]
    root = ET.Element("sdf", version="1.6")
    root.append(ET.Comment(f" {note} "))
    world = child(root, "world", name="lab")
    physics = child(world, "physics", name="default_physics", type="ode")
    child(physics, "max_step_size", "0.001")
    child(physics, "real_time_factor", "1.0")
    child(physics, "real_time_update_rate", "1000")
    child(world, "gravity", "0 0 -9.81")
    camera = child(child(world, "gui"), "camera", name="user_camera")
    cx, cy = to_world(geometry, w / 2, h / 2)
    child(camera, "pose", fmt(cx, cy, geometry["overview_camera_height_m"], 0,
                              math.pi / 2 - 0.001, t["yaw_rad"] + math.pi / 2))
    child(camera, "view_controller", "orbit")
    child(camera, "projection_type", "perspective")
    sun = child(world, "light", name="sun", type="directional")
    child(sun, "pose", "0 0 10 0 0 0")
    child(sun, "diffuse", "0.8 0.8 0.8 1")
    child(sun, "specular", "0.2 0.2 0.2 1")
    child(sun, "direction", "-0.5 0.1 -0.9")

    ground = child(world, "model", name="ground_plane")
    child(ground, "static", "true")
    link = child(ground, "link", name="ground")
    for tag in ("collision", "visual"):
        part = child(link, tag, name="ground")
        plane = child(child(part, "geometry"), "plane")
        child(plane, "normal", "0 0 1")
        child(plane, "size", "100 100")
        if tag == "visual":
            material = child(part, "material")
            child(material, "ambient", GROUND_RGBA)
            child(material, "diffuse", GROUND_RGBA)

    walls = child(world, "model", name="map_walls")
    child(walls, "static", "true")
    tx, ty, _ = t["translation_m"]
    child(walls, "pose", fmt(tx, ty, 0, 0, 0, t["yaw_rad"]))
    for wall in geometry["walls"]:
        x0, y0, x1, y1 = wall["bounds_m"]
        link = child(walls, "link", name=wall["name"])
        child(link, "pose", fmt((x0 + x1) / 2, (y0 + y1) / 2, height / 2, 0, 0, 0))
        size = fmt(x1 - x0, y1 - y0, height)
        child(child(child(link, "collision", name="collision"), "geometry"), "box").append(_size(size))
        visual = child(link, "visual", name="visual")
        child(child(visual, "geometry"), "box").append(_size(size))
        material = child(visual, "material")
        child(material, "ambient", WALL_RGBA)
        child(material, "diffuse", WALL_RGBA)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def _size(text):
    item = ET.Element("size")
    item.text = text
    return item


def _wall_corners(geometry, bounds):
    x0, y0, x1, y1 = bounds
    return [to_world(geometry, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def _overlaps(cell, corners, axes):
    """Separating-axis test with a strict overlap: touching edges do not count."""
    for ax, ay in axes:
        a = [ax * x + ay * y for x, y in cell]
        b = [ax * x + ay * y for x, y in corners]
        if min(max(a), max(b)) - max(min(a), min(b)) <= EPS:
            return False
    return True


def raster(geometry):
    """Return (origin_xy, width, height, rows top-first) for the trinary map."""
    m = geometry["map"]
    res, pad = m["resolution_m"], m["padding_m"]
    w, h = geometry["arena_size_m"]
    corners = _wall_corners(geometry, (0, 0, w, h))
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    if m.get("grid_centred"):
        # cell edges symmetric about the arena centre: a mirror-symmetric arena rasterises
        # to a mirror-symmetric map (snapping to multiples of res would not)
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        nx = math.ceil(round((cx - min(xs) + pad) / res, 6))
        ny = math.ceil(round((cy - min(ys) + pad) / res, 6))
        ox, oy = round(cx - nx * res, 9), round(cy - ny * res, 9)
        width, height = 2 * nx, 2 * ny
    else:
        snap = lambda v, f: f(round(v / res, 6)) * res  # noqa: E731
        ox, oy = round(snap(min(xs) - pad, math.floor), 9), round(snap(min(ys) - pad, math.floor), 9)
        width = math.ceil(round((max(xs) + pad - ox) / res, 6))
        height = math.ceil(round((max(ys) + pad - oy) / res, 6))

    yaw = geometry["world_from_arena"]["yaw_rad"]
    axes = [(1, 0), (0, 1), (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))]
    walls = [_wall_corners(geometry, wall["bounds_m"]) for wall in geometry["walls"]]
    boxes = [(min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))
             for c in walls]
    t = geometry["world_from_arena"]
    c, s = math.cos(-yaw), math.sin(-yaw)

    rows = []
    for row in range(height - 1, -1, -1):
        out = bytearray()
        for col in range(width):
            x0, y0 = ox + col * res, oy + row * res
            cell = ((x0, y0), (x0 + res, y0), (x0 + res, y0 + res), (x0, y0 + res))
            hit = any(b[0] < x0 + res and x0 < b[2] and b[1] < y0 + res and y0 < b[3]
                      and _overlaps(cell, wc, axes) for b, wc in zip(boxes, walls))
            if hit:
                out.append(m["occupied_pixel"])
                continue
            dx, dy = x0 + res / 2 - t["translation_m"][0], y0 + res / 2 - t["translation_m"][1]
            ax, ay = c * dx - s * dy, s * dx + c * dy
            inside = 0 <= ax <= w and 0 <= ay <= h
            out.append(m["free_pixel"] if inside else m["unknown_pixel"])
        rows.append(bytes(out))
    return (ox, oy), width, height, rows


def build_map(geometry, notes, image_name):
    m = geometry["map"]
    (ox, oy), width, height, rows = raster(geometry)
    pgm = f"P5\n# {notes['pgm']}\n{width} {height}\n255\n".encode() + b"".join(rows)
    lines = [f"# {notes['map_yaml']}"]
    if geometry["world_from_arena"]["yaw_rad"]:
        lines.append("# world-aligned raster: origin yaw is zero even though the arena is rotated")
    lines += [f"image: {image_name}", "mode: trinary", f"resolution: {m['resolution_m']:g}",
              f"origin: [{ox:g}, {oy:g}, 0]", "negate: 0",
              f"occupied_thresh: {m['occupied_thresh']:g}", f"free_thresh: {m['free_thresh']:g}"]
    return "\n".join(lines) + "\n", pgm


def build(name, out_dir=None):
    files = arena_files(name)
    geometry = json.loads(files["geometry"].read_text())
    validate(geometry)
    notes = {**DEFAULT_NOTES, **geometry.get("generated_notes", {})}
    targets = {key: files[key] for key in ("world", "map", "pgm")}
    if out_dir:
        targets = {key: Path(out_dir) / path.name for key, path in targets.items()}
    map_yaml, pgm = build_map(geometry, notes, targets["pgm"].name)
    for key, data in (("world", build_world(geometry, notes["world"])), ("map", map_yaml.encode()), ("pgm", pgm)):
        targets[key].parent.mkdir(parents=True, exist_ok=True)
        targets[key].write_bytes(data)
        print(f"wrote {targets[key].relative_to(LAB) if targets[key].is_relative_to(LAB) else targets[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arena", nargs="?", default="", help=f"one of {', '.join(ARENAS)} (default $ARENA or practice)")
    parser.add_argument("--out", help="write here instead of worlds/ and maps/")
    args = parser.parse_args()
    build(arena_name(args.arena), args.out)


if __name__ == "__main__":
    main()
