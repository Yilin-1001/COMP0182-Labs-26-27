"""Blind-search settings file -> keyword arguments (ROS-free).

blind_search.py and the offline tests both build their settings here, so offline tuning
exercises the same values as `make blind`.
"""

import math
import os
from pathlib import Path

import yaml

from coverage import CAMERA_AHEAD_M, CoverageSettings
from doors import DoorSettings

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
CONFIGS = {"practice": HERE / "config.yaml", "real": HERE / "config_real.yaml"}
NAV_TUNING = {"practice": LAB / "config/nav_tuning.yaml", "real": LAB / "config/nav_tuning_real.yaml"}


def config_path(arena: str, override: str = "") -> Path:
    """The settings file: override if given, else the arena's own file."""
    if override:
        path = Path(override).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()
    return CONFIGS.get(arena, CONFIGS["practice"])


def nav_tuning_path(arena: str) -> Path:
    """NAV_TUNING if set (as make nav reads it), else the arena's own Nav2 tuning file."""
    override = os.environ.get("NAV_TUNING", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    path = NAV_TUNING.get(arena, NAV_TUNING["practice"])
    return path if path.is_file() else NAV_TUNING["practice"]


def load(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def for_robot(cfg: dict, robot: str, sim: bool) -> dict:
    """Select the Gazebo lens or the named physical camera in either arena."""
    profiles = load(LAB / "config/camera_intrinsics_real.yaml")
    calibration = profiles["sim"] if sim else profiles.get(robot)
    if calibration is None:
        return cfg
    fx, _, cx = calibration["K"][0]
    hfov = math.atan(cx / fx) + math.atan((calibration["width"] - cx) / fx)
    left, right = lens_edges_deg(calibration)
    camera = dict(cfg["camera"], calibration=calibration, hfov_deg=math.degrees(hfov),
                  half_left_deg=left, half_right_deg=right)
    # Keep adjacent stationary views overlapping when the calibrated lens is narrower.
    mission = cfg["mission"].copy()
    usable_deg = camera["hfov_deg"] * cfg["coverage"]["fov_fraction"]
    max_step = 360.0 / math.ceil(360.0 / usable_deg)
    mission["start_spin_step_deg"] = min(mission.get("start_spin_step_deg", 90.0), max_step)
    return dict(cfg, camera=camera, mission=mission)


def lens_edges_deg(calibration: dict):
    """Angles from the optical axis to the left and right image edges, through K and D."""
    import cv2
    import numpy as np

    K = np.asarray(calibration["K"], dtype=float)
    D = np.asarray(calibration["D"], dtype=float)
    cy = K[1, 2]
    edges = np.array([[[0.0, cy]], [[calibration["width"] - 1.0, cy]]])
    x = cv2.undistortPoints(edges, K, D).reshape(-1, 2)[:, 0]
    return math.degrees(math.atan(-x[0])), math.degrees(math.atan(x[1]))


def coverage_settings(cfg: dict, marker_side_m: float | None = None) -> CoverageSettings:
    """marker_side_m (with a calibrated camera): mark only walls where a sign would fit in the image."""
    c, cam = cfg["coverage"], cfg["camera"]
    edges = {}
    if marker_side_m and "half_left_deg" in cam:
        edges = dict(half_left_rad=math.radians(cam["half_left_deg"]),
                     half_right_rad=math.radians(cam["half_right_deg"]), marker_half_m=0.5 * marker_side_m)
    return CoverageSettings(**edges,
        hfov_rad=math.radians(cfg["camera"]["hfov_deg"]), fov_fraction=c["fov_fraction"],
        ray_step_deg=c.get("ray_step_deg", CoverageSettings.ray_step_deg), max_range=c["max_range"],
        max_incidence_deg=c["max_incidence_deg"],
        candidate_spacing=c["candidate_spacing"], candidate_max_cost=c["candidate_max_cost"],
        unknown_weight=c["unknown_weight"], travel_weight=c["travel_weight"],
        min_gain=c["min_gain"], pocket_opening_radius=c["pocket_opening_radius"],
        pocket_wall_weight=c["pocket_wall_weight"], room_look_min_gain=c["room_look_min_gain"],
        room_min_area=c["room_min_area"], room_match_radius=c["room_match_radius"],
        pocket_min_area=c["pocket_min_area"], blacklist_radius=c["blacklist_radius"],
        min_range=c["min_range"])


def marker_task(cfg: dict, arena: str, sim: bool):
    """(marker id -> fruit, black-square side in m, ArUco dictionary name) for SIM or REAL.

    blind_search.py (the key) and scripts/camera_decoder.py (side and dictionary for
    detection and solvePnP) both read it here, so they cannot disagree.
    """
    from arenas import arena_files  # scripts/ is on the path of both callers

    key_file = arena_files(arena)["task"] if sim else LAB / "config/real_mission.yaml"
    task = load(key_file)
    key = {int(k): str(v) for k, v in task["marker_id_to_fruit"].items()}
    side = cfg["camera"]["marker_side_m"] or task.get("markers", {}).get("black_square_m")
    if not side:
        raise ValueError(f"Set camera.marker_side_m in the blind settings (no size in {key_file.name})")
    return key, float(side), task.get("marker_dictionary", "DICT_4X4_50")


def room_look_method(cfg: dict) -> str:
    """How exploration finds rooms: "doors" (door midpoints) or "pockets" (the earlier room looks)."""
    method = cfg["mission"].get("room_look", "doors")
    if method not in ("doors", "pockets"):
        raise ValueError(f"mission.room_look must be doors or pockets, not {method!r}")
    return method


def door_settings(cfg: dict) -> DoorSettings:
    d, c = cfg["doors"], cfg["coverage"]
    return DoorSettings(
        min_width=d["min_width"], max_width=d["max_width"], probe=d["probe"], open_jump=d["open_jump"],
        cluster_radius=d["cluster_radius"], closed_fraction=d["closed_fraction"],
        room_max_area=d["room_max_area"], room_max_depth=d["room_max_depth"], depth_margin=d["depth_margin"],
        area_ratio=d["area_ratio"], room_min_area=c["room_min_area"], room_min_depth=d["room_min_depth"],
        view_distances=tuple(d["view_distances"]), view_max_cost=cfg["room"]["view_max_cost"],
        match_radius=d["match_radius"], min_gain=d["min_gain"],
        stay_min_gain=d["stay_min_gain"])


def profile_kwargs(cfg: dict) -> dict:
    r = cfg["room"]
    return dict(side_cap=r["side_cap"], sustain=r["door_sustain"], near_wall_t=r["near_wall_t"],
                width_jump=r["width_jump"], back_window=tuple(r["back_window"]))


def revisit_samples(coverage):
    """Base-to-sign radii and front-first angles for a camera aimed at the sign."""
    near = coverage["min_range"] + CAMERA_AHEAD_M
    far = coverage["max_range"]
    # Keep the preferred order, with a reachable near option for small rooms.
    radii = [d for d in (0.9, 0.7, 0.5, 1.1, 1.4) if near <= d <= far]
    if near <= far and near not in radii:
        radii.append(near)
    limit = coverage["max_incidence_deg"]
    angles = [0.0]
    for i in range(1, math.ceil(limit / 10) + 1):
        angle = min(10 * i, limit)
        angles.extend((angle, -angle))
    return radii, angles


def view_kwargs(cfg: dict, exclude=()) -> dict:
    """Arguments for view_pose without a door line (the outside_* ones are added with one)."""
    r = cfg["room"]
    return dict(max_view_angle_deg=r["max_view_angle_deg"], max_cost=r["view_max_cost"],
                fallback_distance=r["fallback_view_distance"], exclude=list(exclude),
                min_distance=r["view_min_distance"], max_distance=r["view_max_distance"],
                max_lateral=r["view_max_lateral"])


def door_kwargs(cfg: dict) -> dict:
    r = cfg["room"]
    return dict(outside_margin=r["outside_margin"], min_outside=r["min_outside"], max_outside=r["max_outside"])


def park_kwargs(cfg: dict) -> dict:
    r = cfg["room"]
    return dict(back_clearance=r["back_clearance"], door_clearance=r["door_clearance"],
                side_clearance=r["side_clearance"], fallback_from_wall=r["fallback_park_from_wall"],
                max_lateral=r["park_max_lateral"], min_from_view=r["park_min_from_view"])


def costmap_kwargs(tuning: dict) -> dict:
    """grid.inflate arguments matching Nav2's global costmap for a nav_tuning file."""
    return dict(inscribed=tuning["body_radius_m"] + tuning["body_clearance_m"],
                radius=tuning["obstacle_cost_radius_m"], scaling=tuning["obstacle_cost_decay_factor"])
