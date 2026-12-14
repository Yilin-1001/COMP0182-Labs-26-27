"""Run the trial design (scripts/trial_design.py) in the SIM, one case after another.

For each case: make sim (headless, the case's task file and start pose), mapping, nav,
decode, then make blind; the blind result, the logs and the spawn record go to
<out>/case_NN/, with outcome.json. Everything a case started is stopped before the
next one, and the batch stops if anything is left over.

* SIM settings come from .env.sim (ENV_FILE), never .env.
* A case already holding outcome.json is skipped, so a stopped batch can resume.
* Infrastructure failures (the SIM, the map or Nav2 not coming up) are retried with
  the same case, up to --retries times; they are recorded, not counted as results.
* Another Gazebo on this machine (another batch) skews the timing and starves the
  start-up: the batch waits until it has gone.

  python3 scripts/run_trials.py [--cases 1-3] [--out DIR]
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arenas import LAB  # noqa: E402

DESIGN = LAB / "docs/figures/random_trials/design"
OUT = LAB / "docs/figures/random_trials/runs"
RESULTS = LAB / "blind/results"
STAGES = (("sim", 20), ("mapping", 15), ("nav", 20), ("decode", 8))
INFRA = ("Timed out waiting for", "spawn_entity", "No pose estimate for the robot")


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def parse_cases(spec, n):
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def gazebo_pids():
    r = subprocess.run(["pgrep", "-x", "gzserver"], capture_output=True, text=True)
    return [int(p) for p in r.stdout.split()]


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_groups(procs):
    """Stop each make and its process group; the groups still holding a process."""
    def alive():
        for p in procs:
            p.poll()  # reap the make itself: an unreaped zombie still counts as a group member
        return [p.pid for p in procs if group_alive(p.pid)]

    for sig, wait in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 3)):
        for g in alive():
            os.killpg(g, sig)
        deadline = time.time() + wait
        while time.time() < deadline and alive():
            time.sleep(0.5)
    return alive()


def run_case(case, out, env, max_blind_s):
    out.mkdir(parents=True, exist_ok=True)
    st = case["start"]
    start = f"{st['x']},{st['y']},{st['yaw']}"
    procs = {}

    def launch(name, *args):
        fh = open(out / f"{name}.log", "w")
        p = subprocess.Popen(["make", name, *args], cwd=LAB, env=env, stdout=fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        procs[name] = p
        return p

    t_case = time.time()
    try:
        for name, settle in STAGES:
            args = ("GUI=false", f"MARKERS={case['task_file']}", f"START={start}") if name == "sim" else ()
            launch(name, *args)
            time.sleep(settle)
            if procs[name].poll() is not None:
                return {"kind": "infra", "error": f"make {name} exited early ({procs[name].returncode})"}
        t_blind = time.time()
        blind = launch("blind")
        try:
            blind.wait(timeout=max_blind_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(blind.pid, signal.SIGINT)
            try:
                blind.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
            timed_out = True
        wall_s = round(time.time() - t_blind, 1)
    finally:
        left = stop_groups(list(procs.values()))
        if left:  # never start the next case on top of a leftover SIM
            raise RuntimeError(f"case {case['case']}: process groups {left} did not stop")

    text = (out / "blind.log").read_text(errors="replace")
    stopped = re.search(r"MISSION STOPPED: (.*)", text)
    m = re.search(r"Result written to (\S+\.json)", text)
    result = None
    if m and Path(m.group(1)).exists() and Path(m.group(1)).stat().st_mtime >= t_blind - 1:
        src = Path(m.group(1))
        shutil.copy(src, out / "result.json")
        if src.with_suffix(".maps.npz").exists():
            shutil.copy(src.with_suffix(".maps.npz"), out / "result.maps.npz")
        result = json.loads(src.read_text())
    for extra in (".sim_spawn.json",):
        if (LAB / extra).exists():
            shutil.copy(LAB / extra, out / extra.lstrip("."))
    outcome = {"case": case["case"], "blind_wall_s": wall_s, "case_wall_s": round(time.time() - t_case, 1),
               "timed_out": timed_out, "status": result and result.get("status"),
               "error": stopped.group(1) if stopped else None}
    spawn = (result or {}).get("sim_spawn", {}).get("pose_arena")
    if result is None or (stopped and any(k in stopped.group(1) for k in INFRA)):
        outcome["kind"] = "infra"
    elif spawn is None or max(abs(a - b) for a, b in zip(spawn, (st["x"], st["y"], st["yaw"]))) > 1e-3:
        outcome["kind"] = "infra"
        outcome["error"] = f"spawn record {spawn} is not the case start {start}"
    else:
        outcome["kind"] = "result"
    return outcome


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design", type=Path, default=DESIGN)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cases", default="", help="e.g. 1-3,7 (default: all)")
    parser.add_argument("--retries", type=int, default=2, help="extra tries after an infrastructure failure")
    parser.add_argument("--max-blind-s", type=float, default=1100.0, help="stop make blind after this long")
    args = parser.parse_args(argv)

    design = json.loads((args.design / "design.json").read_text())
    cases = {c["case"]: c for c in design["cases"]}
    env = dict(os.environ, ENV_FILE=".env.sim", REAL_MAP="custom")
    env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    for key in ("MAS_NETWORK", "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE",
                "FASTDDS_ENVIRONMENT_FILE"):
        env.pop(key, None)
    for n in parse_cases(args.cases, len(cases)):
        out = args.out / f"case_{n:02d}"
        if (out / "outcome.json").exists():
            log(f"case {n}: done before, skipped")
            continue
        attempts = []
        for attempt in range(1 + args.retries):
            while gazebo_pids():
                log(f"case {n}: another Gazebo is running ({gazebo_pids()}); waiting")
                time.sleep(60)
            log(f"case {n}: attempt {attempt + 1}, start {cases[n]['start']}")
            if out.exists():
                shutil.rmtree(out)
            outcome = run_case(cases[n], out, env, args.max_blind_s)
            attempts.append({k: outcome.get(k) for k in ("kind", "error", "case_wall_s")})
            log(f"case {n}: {outcome['kind']}, status {outcome.get('status')}, {outcome.get('error') or ''}")
            if outcome["kind"] == "result":
                break
        outcome["attempts"] = attempts
        (out / "outcome.json").write_text(json.dumps(outcome, indent=1) + "\n")


if __name__ == "__main__":
    main()
