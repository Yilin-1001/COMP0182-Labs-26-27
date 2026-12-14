"""Run one Challenge 2 episode from 8/ after sourcing the ROS Humble overlay."""
from __future__ import annotations

import argparse
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from pathlib import Path

import yaml

from marl_swap.ros2_executor import METHODS, ROBOTS, load_scenario


def ready(stage: str, text: str, names=ROBOTS.values()) -> bool:
    if stage == "sim":
        return all(f"Successfully spawned entity [{ns}]" in text for ns in names)
    suffix = "navigation" if stage == "nav" else "localisation"
    managers = {f"{ns}.lifecycle_manager_{suffix}" for ns in names}
    if stage == "localise":
        managers.add("lifecycle_manager_map")
    active = [line for line in text.splitlines() if "Managed nodes are active" in line]
    return all(any(f"[{name}]" in line for line in active) for name in managers)


def stop(process):
    # Each launch owns one process group. Leave other Gazebo sessions alone.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        try:
            process.wait(timeout=12)
            return
        except subprocess.TimeoutExpired:
            pass


def stop_viewer(process, log):
    """Run after owned sensor publishers exit, so RViz can drain scene updates."""
    stop(process)
    for line in log.read_text(errors="replace").splitlines():
        if "process has died" in line and "rviz2" in line:
            print(f"RViz exited abnormally. See {log}", file=sys.stderr)
            break


def start(stack, out, stage, cfg, names):
    for attempt in range(1, 4):
        log = out / f"{stage}-{attempt}.log"
        print(f"Starting {stage} ({attempt}/3)  {log}", flush=True)
        with log.open("w") as stream:
            process = subprocess.Popen([*cfg, stage], start_new_session=True,
                                       stdout=stream, stderr=subprocess.STDOUT)
        with ExitStack() as trial:
            trial.callback(stop, process)
            deadline = time.monotonic() + 75
            while process.poll() is None and time.monotonic() < deadline:
                text = log.read_text(errors="replace")
                if ready(stage, text, names):
                    stack.enter_context(trial.pop_all())
                    return
                if "/change_state (timeout)" in text or "Aborting bringup" in text:
                    break  # a missed lifecycle response leaves the manager waiting indefinitely
                time.sleep(0.5)
    raise RuntimeError(f"{stage} did not become ready, see {log}")


def check_domain():
    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node("swap_clock_check")
    try:
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.count_publishers("/clock"):
                raise RuntimeError("ROS domain already has /clock. Select a free --domain.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def run_executor(cmd):
    code = subprocess.run(cmd).returncode
    if code == os.EX_TEMPFAIL:
        print("Retrying executor discovery before dispatch", flush=True)
        return subprocess.run(cmd).returncode
    return code


def custom_spawn(specs, *, metres=False):
    """Gazebo spawn poses only. AMCL and task construction never read these values."""
    from marl_swap import ros2_executor as rx
    from marl_swap.manual_swap import start_cell, check_clearance

    grid = rx.ArenaGrid.load(rx.DEFAULT_OUT)
    positions, cells, angles = {}, {}, {}
    for spec in specs:
        name, a, b, degrees = spec.split(",")
        name = name.upper()
        if name not in ROBOTS or name in positions:
            raise ValueError(f"Unknown or repeated robot {name}")
        if metres:
            xy = (float(a), float(b))
        else:
            cell = (int(a), int(b))
            if cell not in grid.cells:
                raise ValueError(f"{name}: {cell} is not a free cell")
            xy = tuple(round(v, 10) for v in grid.to_map(grid.center(cell)))
        angle = float(degrees)
        if not all(map(math.isfinite, (*xy, angle))):
            raise ValueError(f"{name}: coordinates and heading must be finite")
        cells[name] = start_cell(grid, name, xy)
        positions[name] = xy
        angles[name] = math.radians(math.remainder(angle, 360.0))
    if sorted(positions) not in (list("AB"), list("ABC")):
        raise ValueError("Specify A and B, optionally C")
    check_clearance(grid, cells, positions)
    return sorted(positions), yaml.safe_dump([
        dict(robot_name=ROBOTS[n], x=positions[n][0], y=positions[n][1], yaw=angles[n])
        for n in sorted(positions)], sort_keys=False)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, required=True, help="unused local ROS domain (0-101)")
    parser.add_argument("--out-dir", type=Path, help="new directory for logs and trace")
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument("--scenario")
    starts.add_argument("--start", action="append", metavar="A,I,J,DEG",
                        help="one entry per robot, grid column/row and map heading in degrees")
    starts.add_argument("--start-map", action="append", metavar="A,X,Y,DEG",
                        help="one entry per robot, map metres and heading in degrees")
    parser.add_argument("--sensor-replay", action="store_true",
                        help="Gazebo batch only: automatic AMCL seeds, frozen starts, sensor feedback")
    parser.add_argument("--sensor-only", action="store_true",
                        help="manual swap using TF and odometry, with optional independent Gazebo audit")
    parser.add_argument("--dry-run", action="store_true",
                        help="manual localisation and selected method preview only, without starting navigation")
    parser.add_argument("--manual-localisation", action="store_true",
                        help="initialise AMCL via RViz and rotate the measured start cells")
    parser.add_argument("--robots", type=int, choices=(2, 3), help="manual mode, default 2")
    parser.add_argument("--id")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--no-delays", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--rviz", action="store_true", help="show the same robots in RViz during execution")
    args = parser.parse_args(argv)
    if not 0 <= args.domain <= 101:
        parser.error("choose a local domain from 0 to 101")
    args.spawn_yaml = None
    args.sensor_only = args.sensor_only or args.dry_run
    if args.start or args.start_map:
        if args.id:
            parser.error("--id only applies to scenario files")
        try:
            args.names, args.spawn_yaml = custom_spawn(args.start or args.start_map, metres=bool(args.start_map))
        except ValueError as error:
            parser.error(str(error))
    if args.sensor_only or args.spawn_yaml:
        args.manual_localisation = True
    if args.sensor_replay:
        if args.manual_localisation or not args.scenario or args.method not in (None, "cbs_adg"):
            parser.error("--sensor-replay requires an automatic Gazebo CBS scenario")
        args.method, args.no_delays = "cbs_adg", True
    if args.manual_localisation:
        args.method = args.method or "cbs_adg"
        if args.method == "follow":
            parser.error("manual localisation needs a live planner, not a frozen reference")
        if not args.scenario and not args.spawn_yaml:
            if args.robots == 3:
                args.scenario, args.id = "marl_swap/data/test_S3.json", "S3-0002"
            else:
                args.scenario = "marl_swap/data/scenario_swap2.json"
        if not args.spawn_yaml:
            task, _ = load_scenario(Path(args.scenario), args.id)
            args.names = sorted(task.starts)
        if len(args.names) not in (2, 3) or (args.robots and args.robots != len(args.names)):
            parser.error("--robots does not match the selected spawn scenario")
        args.out_dir = args.out_dir or Path(time.strftime("results/challenge2/manual_%Y%m%d_%H%M%S"))
    else:
        if args.robots or not args.out_dir:
            parser.error("automatic mode requires --out-dir and takes robot count from --scenario")
        args.scenario = args.scenario or "marl_swap/data/scenario_h.json"
        args.method = args.method or "follow"
    return args


def main():
    args = options()
    if os.environ.get("MAS_NETWORK") in ("dds", "zenoh") or os.environ.get("RMW_IMPLEMENTATION") == "rmw_zenoh_cpp":
        raise SystemExit("Source network/env_sim.sh before running Gazebo")
    port = 11861 + args.domain
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1", USE_SIM_TIME="true",
                      GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}", GAZEBO_IP="127.0.0.1",
                      GAZEBO_MODEL_DATABASE_URI="")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    os.environ["ROS_LOG_DIR"] = str(out.resolve() / "ros")
    check_domain()
    exe = [sys.executable, "-m", "marl_swap.ros2_executor"]
    robots = out / "robots.yaml"
    if args.spawn_yaml:
        robots.write_text(args.spawn_yaml)
        print(args.spawn_yaml, flush=True)
        names = tuple(ROBOTS[n] for n in args.names)
    else:
        scenario = ["--scenario", args.scenario] + (["--id", args.id] if args.id else [])
        task, _ = load_scenario(Path(args.scenario), args.id)
        names = tuple(ROBOTS[n] for n in task.starts)
        subprocess.run([*exe, "spawn-file", *scenario, "--out", robots], check=True)
    cfg = ["make", "ARENA=real", f"ROBOTS={robots}", f"ROS_DOMAIN_ID={args.domain}",
           "ROS_LOCALHOST_ONLY=1", "USE_SIM_TIME=true", f"GUI={str(args.gui).lower()}", "CAMERA=false"]
    if args.manual_localisation:
        cfg.append("MANUAL_LOCALISATION=true")
    with ExitStack() as viewer_stack, ExitStack() as stack:
        for stage in ("sim", "localise") if args.manual_localisation else ("sim", "localise", "nav"):
            start(stack, out, stage, cfg, names)
        if args.rviz:
            with (out / "rviz.log").open("w") as stream:
                viewer = subprocess.Popen([*cfg, "rviz"], start_new_session=True,
                                          stdout=stream, stderr=subprocess.STDOUT)
            viewer_stack.callback(stop_viewer, viewer, out / "rviz.log")
        if args.manual_localisation:
            from marl_swap.manual_swap import run_manual
            return run_manual(args.names, args.method, out, sensor_only=args.sensor_only, dry_run=args.dry_run,
                              start_nav=lambda: start(stack, out, "nav", cfg, names))
        # Only retry startup. Once a run begins, propagate its first result unchanged.
        cmd = [*exe, "run", *scenario, "--method", args.method, "--out", out / "result.json"]
        if args.sensor_replay:
            cmd.append("--sensor-replay")
        if args.no_delays:
            cmd.append("--no-delays")
        return run_executor(cmd)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
