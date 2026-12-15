# Recording the physical runs

One bag per run, recorded in its own terminal on the workstation. The recorder only listens.
Start it **before** the run and press Ctrl+C **after** the robots have stopped. The closing
table lists message counts and marks required topics without data as `MISSING`.

| | Command | Records |
|---|---|---|
| Challenge 1, one robot | `make -C 7 bag LABEL=complex_run1` | scan, odometry, TF, SLAM map, costmap, plans, velocity commands, ArUco poses, search markers, H.264 camera |
| Challenge 2, swap | `make -C 8 bag LABEL=swap3_run1` | the same basics for every robot, AMCL poses, each stage of the velocity chain, FollowPath status, previewed paths |

Source the run's network profile first (`source network/env_zenoh.sh`). Recordings go to
`bags/data/<challenge>_<label>_<time>/` (ignored by Git) with `bag/`, `info.json` and `record.log`.
`VIDEO=on|off` overrides the camera choice. By default it is on for Challenge 1 over Zenoh, off over
Fast DDS (the robot would send a second copy over Wi-Fi) and off for Challenge 2.

**Replay only with `bags/play.sh bags/data/<recording>`.** A bag contains `/<robot>/cmd_vel`: a plain
`ros2 bag play` on the robots' domain would drive them. The script always uses the local SIM profile.

After a crash without `metadata.yaml`: `ros2 bag reindex bags/data/<recording>/bag`.

# Three-robot swap

A goes to B's place, B to C's and C to A's, with the shared DQN policy. Order A B C is the order of
`REAL_ROBOTS` in `network/.env`.

1. `cp network/.env.three_robots network/.env`, then check the names, addresses and `REAL_DOMAIN`.
   All three Pis must run their bringup on that **one** domain, with Zenoh. The file is local to this
   machine; on another one start from `network/.env.example`.
2. Place the robots near these cell centres (custom map, metres; within 6 cm, any heading):

   | Layout | A | B | C | Policy steps |
   |---|---|---|---|---|
   | Corridor, try first | (0.965, 1.575) | (1.565, 0.975) | (2.165, 1.575) | 10 |
   | Rooms B1, F1, B3 | (0.665, 2.475) | (0.665, 0.375) | (2.465, 2.475) | 26 |

3. Run, each in its own terminal from the repository root:

   ```bash
   ./network/start_router.sh                                              # 1, keep open
   source network/env_zenoh.sh && ./network/check_network.sh && make -C 8 check-hardware   # 2
   source network/env_zenoh.sh && make -C 8 bag LABEL=swap3_run1          # 3, keep open
   ./8/run_real_dqn.sh                                                    # 4
   ```

4. In RViz use **2D Pose Estimate** for A, then B, then C. To redo one, type its letter and Enter in
   terminal 4 first. Wait for `READY`, check the previewed paths and the clear arena, type `GO`.
5. Ctrl+C in terminal 4 stops all robots. Any stale scan, lost localisation, or estimated separation
   under 0.345 m stops them too. The terminal prints the recording directory at startup.

Limits: 0.06 m/s and 0.3 rad/s, 15 minutes per run. To rehearse localisation and the preview without
motion, use `make -C 8 localise`.

## Automatic RViz video and waypoint logs

For a supervised run, `./8/run_real_dqn.sh` creates
`8/recordings/swap2_YYYYMMDD_HHMMSS/` or `8/recordings/swap3_YYYYMMDD_HHMMSS/`.
Use `--out-dir` to select a new directory. The ROS bag in step 3 is optional for
screen recording and stays in `bags/data/`. Preview-only sessions keep their
`8/results/challenge2/` location and do not record a video.

- `rviz.mp4` captures just this run's RViz window via X11/XWayland. Keep it visible
  and at its original size. FFmpeg encodes H.264 at 12 fps, CRF 23, without audio.
  It records up to 40 minutes including setup, and normally stops five seconds
  after the result is written. Check `ffmpeg.log` if the terminal warns about video.
  Missing capture tools do not prevent the swap.
- `terminal.log` contains the supervisor output, including the hardware check and
  live waypoint reports. Localisation, RViz and each controller have separate logs.
- `preview.json` contains predicted paths. The DQN selects actions again online.
  `live_scenario.json`, `result.json` and `result.trace.json` store the confirmed
  scenario, execution events and sampled trajectories.
- `waypoints.csv` has one row per robot per online decision, written in completion
  order. Group by `step` and `robot`. Times are seconds from controller start.
  Duration includes any deferred start and retries. Coordinates are metres in
  the map frame. MOVE targets are FollowPath waypoints. ARRIVED uses the measured
  map pose when the controller confirms arrival. WAIT holds the starting pose
  until the next decision or the end of the run. `error_m` is the distance from
  that target to the measured position. STOPPED leaves the unconfirmed endpoint
  and error blank. A run interrupted before GO has no execution rows.
