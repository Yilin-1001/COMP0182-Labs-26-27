"""Hardware localisation and policy preview on the Lab 8 arena. Motion requires explicit DQN opt-in and local confirmation."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import sys
from contextlib import ExitStack
from pathlib import Path

from marl_swap.gazebo_run import ready, stop, stop_viewer
from marl_swap.grid_builder import LAB8
from marl_swap.manual_swap import run_manual
from marl_swap.real_maps import MAPS, planning_grid
from marl_swap.recording import terminal_log, video

AMCL_REAL = LAB8 / "config/amcl_real.yaml"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=tuple(MAPS), default=os.environ.get("REAL_MAP", "custom"))
    parser.add_argument("--domain", type=int, required=True)
    parser.add_argument("--robots", nargs="+", required=True, help="actual namespaces in A B [C] order")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check-config", action="store_true", help="print planned launch arguments offline and exit")
    parser.add_argument("--method", choices=("cbs_adg", "rule", "rule_detour", "dqn"), default="cbs_adg")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="localisation and preview only (default)")
    mode.add_argument("--execute-dqn", action="store_true", help="supervised DQN swap of two or three robots on the selected map")
    parser.add_argument("--localhost-only", action="store_true", help="for isolated tests with local sensor publishers")
    args = parser.parse_args(argv)
    if args.map not in MAPS:
        parser.error("REAL_MAP must be custom or official")
    if not 0 <= args.domain <= 232:
        parser.error("select the robots' ROS domain (0-232)")
    if (len(args.robots) not in (2, 3) or len(set(args.robots)) != len(args.robots)
            or any(not re.fullmatch(r"tb_[A-Za-z0-9_]+", n) for n in args.robots)):
        parser.error("provide two or three distinct tb_ namespaces")
    if args.execute_dqn and (args.method != "dqn" or args.localhost_only):
        parser.error("--execute-dqn requires --method dqn on hardware")
    if args.out_dir is None:
        prefix = f"recordings/swap{len(args.robots)}" if args.execute_dqn else "results/challenge2/real"
        args.out_dir = Path(time.strftime(prefix + "_%Y%m%d_%H%M%S"))
    return args


def launch_args(args, stage):
    if stage not in ("localise", "rviz"):
        raise ValueError("Hardware supports only localisation and RViz")
    cmd = ["ros2", "launch", str(LAB8/"launch/navigation.launch.py"), f"component:={stage}",
           "use_sim_time:=false", "manual_localisation:=true", "camera:=false",
           "robot_names:=" + ",".join(args.robots), f"map_file:={MAPS[args.map]}"]
    if stage == "localise":
        cmd.append(f"amcl_params_file:={AMCL_REAL}")
    return cmd


def check_graph(node, robots):
    for topic in ["/clock", "/map", "/swap/initialpose", *(f"/{ns}/amcl_pose" for ns in robots)]:
        if node.count_publishers(topic):
            raise RuntimeError(f"Existing publisher on {topic}. Check the domain and existing localisation sessions.")


def discover(robots):
    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node("swap_preflight")
    try:
        topics = [f"/{ns}/{key}" for ns in robots for key in ("scan", "odom")]
        started = time.monotonic()
        while time.monotonic() - started < 15:
            rclpy.spin_once(node, timeout_sec=0.1)
            check_graph(node, robots)
            missing = [topic for topic in topics if node.count_publishers(topic) != 1]
            if not missing and time.monotonic() - started >= 2:
                return
        raise RuntimeError(f"Expected one publisher per scan and odom topic. Check {missing}")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main(argv=None):
    args = options(argv)
    names = dict(zip("ABC", args.robots))
    stages = {stage: launch_args(args, stage) for stage in ("localise", "rviz")}
    grid = planning_grid(args.map)
    summary = json.dumps(dict(names=names, domain=args.domain, method=args.method, dry_run=not args.execute_dqn,
                              map=args.map, grid=grid.report(), commands=stages), indent=2)
    if args.check_config:
        print(summary)
        return 0
    mode = os.environ.get("MAS_NETWORK")
    if args.execute_dqn and (not sys.stdin.isatty() or mode != "zenoh"
                             or os.environ.get("RMW_IMPLEMENTATION") != "rmw_zenoh_cpp"):
        raise RuntimeError("Use an interactive terminal with network/env_zenoh.sh")
    if mode and not args.localhost_only:
        if mode == "sim" or str(args.domain) != os.environ.get("ROS_DOMAIN_ID"):
            raise RuntimeError("Source the matching hardware profile and use its domain")
        if args.robots != os.environ.get("MAS_ROBOTS", "").split():
            raise RuntimeError("Robot names and order must match REAL_ROBOTS in network/.env")
    if args.localhost_only and os.environ.get("RMW_IMPLEMENTATION") == "rmw_zenoh_cpp":
        raise RuntimeError("Use network/env_sim.sh for isolated local tests")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    with terminal_log(out):
        print(summary, flush=True)
        return run_session(args, names, stages, mode)


def run_session(args, names, stages, mode):
    out = args.out_dir
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1" if args.localhost_only else "0",
                      USE_SIM_TIME="false", ROS_LOG_DIR=str(out.resolve()/"ros"))
    if mode in ("dds", "zenoh") and not args.localhost_only:
        check = subprocess.run(["make", "check-hardware"], cwd=LAB8, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        print(check.stdout, end="", flush=True)
        check.check_returncode()
    discover(args.robots)
    with ExitStack() as viewer_stack, ExitStack() as stack, ExitStack() as capture:
        for stage, cmd in stages.items():
            log = out/f"{stage}.log"
            with log.open("w") as stream:
                env = dict(os.environ, QT_QPA_PLATFORM="xcb") if stage == "rviz" and args.execute_dqn else None
                process = subprocess.Popen(cmd, start_new_session=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
            if stage == "rviz":
                viewer_stack.callback(stop_viewer, process, log)
                if args.execute_dqn:
                    capture.enter_context(video(out))
            else:
                stack.callback(stop, process)
                deadline = time.monotonic()+60
                while process.poll() is None and time.monotonic() < deadline:
                    if ready(stage, log.read_text(errors="replace"), args.robots):
                        break
                    time.sleep(0.25)
                else:
                    raise RuntimeError(f"Localisation failed to start. See {log}")
        def start_controllers():
            for ns in args.robots:
                log = out / f"{ns}_nav.log"
                cmd = ["ros2", "launch", str(LAB8/"launch/navigate_robot.launch.py"),
                       f"robot_name:={ns}", "hardware_dqn:=true",
                       f"tuning_file:={LAB8}/config/nav_tuning_swap.yaml"]
                with log.open("w") as stream:
                    process = subprocess.Popen(cmd, start_new_session=True, stdout=stream, stderr=subprocess.STDOUT)
                stack.callback(stop, process)
                deadline = time.monotonic() + 45
                while process.poll() is None and time.monotonic() < deadline:
                    if ready("nav", log.read_text(errors="replace"), [ns]):
                        break
                    time.sleep(0.25)
                else:
                    raise RuntimeError(f"Controller startup failed. See {log}")

        return run_manual(list(names), args.method, out, start_nav=start_controllers,
                          dry_run=not args.execute_dqn, hardware_dqn=args.execute_dqn,
                          real_names=names, map_name=args.map)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
