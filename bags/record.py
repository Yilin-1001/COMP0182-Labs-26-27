#!/usr/bin/env python3
"""Record one rosbag of a Challenge 1 or Challenge 2 run (make -C 7 bag, make -C 8 bag).

    bags/record.py c1 complex_run1 --robots tb_112
    bags/record.py c2 swap_run1 --robots tb_112 tb_111 tb_123

Run it in its own terminal with the same network profile as the run, start it before the
run and stop it with Ctrl+C after the robots have stopped. Topics that appear later are
picked up on their own. Each recording is bags/data/<challenge>_<label>_<time>/ with the bag,
info.json and the recorder's log; the closing table shows what was really recorded.

Only topics that already cross the Wi-Fi during a run are recorded, plus the battery state.
The encoded camera stream is recorded when asked for (--video on), or by default for c1 over
Zenoh: the workstation router fetches it once and shares it. Over Fast DDS the robot sends a
second copy to the recorder, and packet loss then costs the marker detector frames.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SHARED = ("/tf", "/tf_static", "/map", "/rosout")
ROBOT = {
    "c1": ("scan", "odom", "cmd_vel", "amcl_pose", "battery_state", "blind/debug", "vision/observations",
           "camera/aruco_detections", "camera/camera_info"),
    "c2": ("scan", "odom", "cmd_vel", "amcl_pose", "battery_state", "initialpose", "cmd_vel_nav",
           "cmd_vel_smoothed", "dqn_checked_vel", "follow_path/_action/status"),
}
EXTRA = {  # Lab 7 runs Nav2 for one robot without a namespace
    "c1": ("/plan", "/cmd_vel_nav", "/cmd_vel_smoothed", "/global_costmap/costmap", "/navigate_to_pose/_action/status"),
    "c2": ("/swap/preview",),
}
REQUIRED = {"c1": ("scan", "odom", "cmd_vel", "camera/aruco_detections"), "c2": ("scan", "odom", "cmd_vel", "amcl_pose")}
VIDEO = "camera/video_encoded"


def topics(challenge, robots, video=False, sim=False):
    keys = ROBOT[challenge] + ((VIDEO,) if video else ())
    return [*SHARED, *(("/clock",) if sim else ()), *EXTRA[challenge], *(f"/{r}/{k}" for r in robots for k in keys)]


def required(challenge, robots, video=False):
    keys = REQUIRED[challenge] + ((VIDEO,) if video else ())
    return ["/tf", "/map", *(f"/{r}/{k}" for r in robots for k in keys)]


def report(metadata, needed):
    """Table of recorded topics, and the required ones without a message."""
    info = metadata["rosbag2_bagfile_information"]
    seconds = info["duration"]["nanoseconds"] / 1e9
    counts = {t["topic_metadata"]["name"]: t["message_count"] for t in info["topics_with_message_count"]}
    lines = [f"{seconds:.1f} s, {info['message_count']} messages"]
    for name in sorted(set(counts) | set(needed)):
        n = counts.get(name, 0)
        flag = "" if n or name not in needed else "   <-- MISSING"
        lines.append(f"  {name:<45}{n:>8}{n / seconds if seconds else 0:>8.1f} Hz{flag}")
    return "\n".join(lines), [name for name in needed if not counts.get(name)]


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("challenge", choices=tuple(ROBOT))
    parser.add_argument("label", nargs="?", default="run")
    parser.add_argument("--robots", nargs="+", required=True)
    parser.add_argument("--video", choices=("auto", "on", "off"), default="auto")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("use letters, digits, _ and - in the label")
    if any(not re.fullmatch(r"tb_[A-Za-z0-9_]+", r) for r in args.robots):
        parser.error("robot names look like tb_112")
    if len(args.robots) != 1 and args.challenge == "c1":
        parser.error("Challenge 1 uses one robot")
    return args


def main(argv=None):
    args = options(argv)
    import yaml

    rmw = os.environ.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    video = args.video == "on" or (args.video == "auto" and args.challenge == "c1" and rmw == "rmw_zenoh_cpp")
    sim = os.environ.get("USE_SIM_TIME") == "true"
    out = DATA / f"{args.challenge}_{args.label}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    names = topics(args.challenge, args.robots, video, sim)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=DATA.parent, text=True,
                            capture_output=True).stdout.strip()
    info = dict(challenge=args.challenge, label=args.label, robots=args.robots, video=video, rmw=rmw, sim=sim,
                domain=os.environ.get("ROS_DOMAIN_ID"), git_commit=commit, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    # WAL journal: if the laptop or the terminal dies, the bag up to then can be recovered
    # with `ros2 bag reindex`. The recorder runs in its own group so that Ctrl+C reaches it once.
    cmd = ["ros2", "bag", "record", "--include-hidden-topics", "--storage-preset-profile", "resilient",
           "-o", str(out / "bag"), *names]
    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stopping.append(1))
    with (out / "record.log").open("w") as log:
        recorder = subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"Recording {', '.join(args.robots)} on domain {info['domain']} over {rmw}, "
          f"video {'on' if video else 'off'}\n  {out}\nCtrl+C to stop, after the robots have stopped.", flush=True)
    while recorder.poll() is None and not stopping:
        time.sleep(0.1)
    if recorder.poll() is None:
        print("\nClosing the bag...", flush=True)
        os.killpg(recorder.pid, signal.SIGINT)
        try:
            recorder.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(recorder.pid, signal.SIGTERM)
            recorder.wait()
    elif not stopping:
        print(f"The recorder stopped by itself, see {out / 'record.log'}", file=sys.stderr)

    metadata = out / "bag" / "metadata.yaml"
    if not metadata.is_file():
        print(f"No metadata.yaml. Try: ros2 bag reindex {out / 'bag'}", file=sys.stderr)
        return 1
    table, missing = report(yaml.safe_load(metadata.read_text()), required(args.challenge, args.robots, video))
    print(table)
    if missing:
        print("NOT USABLE AS IT IS, nothing recorded on: " + ", ".join(missing), file=sys.stderr)
    print(f"Saved {out}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
