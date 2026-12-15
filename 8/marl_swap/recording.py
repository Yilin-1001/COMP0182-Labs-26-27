"""Workstation-only recording for supervised swaps. No ROS publishers."""
import csv
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout

from marl_swap.ros2_executor import nav_waypoint


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.log.write(text)
        return self.console.write(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextmanager
def terminal_log(out):
    with (out / "terminal.log").open("w", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        print(f"Recording directory: {out.resolve()}")
        try:
            yield
        except (Exception, KeyboardInterrupt) as exc:
            print(f"Session ended: {str(exc) or type(exc).__name__}", file=sys.stderr)
            raise


def rviz_window(log):
    # Only capture the process launched for this run, even with other viewers open.
    match = re.search(r"\[rviz2-\d+\]: process started with pid \[(\d+)\]", log.read_text(errors="replace"))
    if not match:
        return None
    tree = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True, timeout=2)
    for line in tree.splitlines():
        if '("rviz2" "rviz2")' not in line or "lab8.rviz" not in line:
            continue
        wid = line.split()[0]
        prop = subprocess.check_output(["xprop", "-id", wid, "_NET_WM_PID"], text=True, timeout=2)
        if prop.strip().endswith("= " + match[1]):
            return wid


@contextmanager
def video(out):
    """Use a separate session so Ctrl+C goes to the robot supervisor first."""
    proc = None
    with (out / "ffmpeg.log").open("w") as log:
        try:
            try:
                if not os.getenv("DISPLAY"):
                    raise RuntimeError("No X11 display")
                deadline = time.monotonic() + 15
                while not (wid := rviz_window(out / "rviz.log")):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Lab 8 RViz window not found")
                    time.sleep(0.25)
                proc = subprocess.Popen([
                    "ffmpeg", "-nostdin", "-loglevel", "warning", "-f", "x11grab",
                    "-window_id", wid, "-draw_mouse", "0", "-framerate", "12", "-i", os.environ["DISPLAY"],
                    "-an", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "23", "-threads", "3", "-pix_fmt", "yuv420p",
                    "-g", "48", "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                    "-t", "00:40:00", str(out / "rviz.mp4")],
                    start_new_session=True, stdout=subprocess.DEVNULL, stderr=log)
                time.sleep(0.5)
                if proc.poll() is not None:
                    raise RuntimeError("FFmpeg failed to start")
                print("Recording RViz at 12 fps. Keep the window visible at its current size.")
            except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                print(f"WARNING: Video unavailable ({error}). See {log.name}", file=sys.stderr)
            yield
            if proc and proc.poll() is None and (out / "result.json").exists():
                time.sleep(5)
        finally:
            if proc:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                        print("WARNING: FFmpeg timed out during shutdown.", file=sys.stderr)
                else:
                    print("WARNING: Video ended early. Check ffmpeg.log.", file=sys.stderr)


class Waypoints:
    """Observe strict-barrier DQN ticks. Keep file and terminal I/O off the control thread."""
    def __init__(self, out, controller, robots):
        self.grid, self.robots = controller.grid, robots
        self.step = self.cursor = 0
        self.pending = {}
        self.items = queue.SimpleQueue()
        self.file = (out / "waypoints.csv").open("w", newline="", buffering=1)
        self.csv = csv.writer(self.file)
        self.csv.writerow("step,robot,namespace,action,status,start_s,end_s,duration_s,start_x_m,start_y_m,"
                          "target_x_m,target_y_m,actual_x_m,actual_y_m,error_m".split(","))
        self.worker = threading.Thread(target=self.write, daemon=True)
        self.worker.start()

    def observe(self, ctrl, obs):
        events = ctrl.log.events[self.cursor:]
        step = len(ctrl.dispatch.decision_ms)
        if events or step != self.step:
            self.cursor += len(events)
            self.step = step
            self.items.put((step, ctrl.elapsed, events, {n: o.pose_xy for n, o in obs.items()}))
        elif ctrl.done and not ctrl.failure:
            self.items.put((step, ctrl.elapsed, [], {n: o.pose_xy for n, o in obs.items()}))

    def close(self, ctrl):
        self.items.put((None, ctrl.elapsed, ctrl.failure, None))
        self.worker.join()
        self.file.close()

    def finish(self, name, now, status, actual=None):
        step, action, start, xy, target = self.pending.pop(name)
        error = math.dist(actual, target) if actual is not None else None
        duration = round(now - start, 3)
        self.csv.writerow([step, name, self.robots[name], action, status, round(start, 3), round(now, 3),
                           duration, *xy, *target, *(actual or (None, None)),
                           round(error, 5) if error is not None else None])
        detail = f" ({actual[0]:.3f}, {actual[1]:.3f}) error={error:.3f} m" if actual is not None else ""
        print(f"[{step:02d} {name} {self.robots[name]}] {status}{detail} {duration:.2f} s", flush=True)

    def write(self):
        last = 0
        last_poses = {}
        while True:
            step, now, events, poses = self.items.get()
            if step is None:
                for n in list(self.pending):
                    stopped = events or self.pending[n][1] == "MOVE"
                    self.finish(n, now, "STOPPED" if stopped else "WAIT_END", None if stopped else last_poses[n])
                return
            last_poses = poses
            for event in events:
                n = event["robot"]
                if event["type"] == "arrive":
                    self.finish(n, now, "ARRIVED", poses[n])
            if step == last:
                continue
            for n in list(self.pending):
                self.finish(n, now, "WAIT_END", poses[n])
            last = step
            targets = {e["robot"]: e["data"]["target"] for e in events if e["type"] == "submit"}
            print(f"--- STEP {step:02d}  t={now:.2f} s  map (m) ---")
            for n, ns in self.robots.items():
                xy = poses[n]
                action = "MOVE" if n in targets else "WAIT"
                target = nav_waypoint(self.grid, tuple(targets[n])) if n in targets else xy
                self.pending[n] = (step, action, now, xy, target)
                print(f"[{n} {ns}] {action} ({xy[0]:.3f}, {xy[1]:.3f}) -> "
                      f"({target[0]:.3f}, {target[1]:.3f})", flush=True)
