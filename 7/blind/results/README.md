# Blind search result files

Every run of `make blind` writes one result file to this folder when it ends,
whether it succeeded or not: `blind_YYYYMMDD_HHMMSS.json`, named after the local
time at which it was written.

## Conventions

- **Frame**: the SLAM map frame `map`. The origin is the spawn point (A unless `make sim`
  was given another `START`); +x points along the start heading (towards the rooms from A)
  and +y to the left.
- **Poses**: `[x, y, yaw]` in metres and radians. yaw = 0 faces +x; counter-clockwise
  is positive.
- **Timestamps**: `*_stamps_ns` are ROS times in nanoseconds (simulation time in SIM).
- **Durations**: `*_s` are wall-clock seconds.

## Top-level structure

```text
{
  "stops":        [...],  every goal chosen during exploration
  "entrances":    {...},  the room entrance of each fruit (output of exploration)
  "start_pose":   [...],  start pose
  "target_fruit": "...",  fruit to park at in this run
  "explore_s":    ...,    duration of the explore phase
  "park":         {...},  the park phase
  "total_s":      ...,    duration of the whole run
  "status":       "...",  outcome
  "markers":      {...}   final position estimate of each sign
}
```

If the run did not finish (an error or Ctrl-C), `status` is `stopped` and the file
holds only the fields produced up to that point. The reason is not written to the
file: see the `MISSION STOPPED: ...` line in the terminal log.

## `stops`: exploration goals, in time order

| Field | Meaning |
|---|---|
| `pose` | Goal pose: where to stop and which way to look |
| `gain` | Number of camera rays from this pose that hit wall not yet seen |
| `tier` | Rule that chose it: `room` = room look; `safety-net/outside` = safety net, standing in the corridor; `safety-net/inside` = safety net, standing inside a room |
| `confirmed` | Fruits whose entrance was already confirmed when this goal was chosen |
| `plan_s` | Time taken to choose this goal |

Notes:
- `stops` lists only room-look and safety-net goals. Entrance confirmations are
  recorded under `entrances`.
- These are **goals**, not necessarily reached. A goal abandoned because a new sign
  was sighted on the way, or one that failed to navigate, still appears here.

## `entrances`: the room entrance of each fruit, keyed by fruit name

| Field | Meaning |
|---|---|
| `id` / `label` | ArUco ID and its fruit |
| `image_stamps_ns` | Stamps of the 3 consecutive frames in which the sign was read at the entrance: the evidence that it is confirmed |
| `view_pose` | Entrance view pose computed from the sign position and the map; the robot drove here to confirm |
| `measured_pose` | Pose actually reached (from localisation). Arrival requires being within 0.25 m and 0.35 rad |
| `refined_view_pose` | Entrance pose recomputed from the close-range, still frames taken on arrival. **This is the pose the park phase uses** |
| `sign_xy` | Sign position on the map |
| `door_from_sign_m` | Distance from the sign to the door line, i.e. how far along the sign's facing direction the room ends. `null` means no door line was found and a fallback distance was used |
| `facing_source` | Source of the sign's facing direction: `wall` = wall normal from the map (used when it agrees with the camera, more accurate); `pnp` = the camera's estimate |
| `room` | Room name: `room_1..3`, numbered left to right as seen when facing the signs (independent of the start pose) |

## `park`: the park phase

| Field | Meaning |
|---|---|
| `room` / `fruit` | Room parked in and its fruit |
| `entrance_check_stamps_ns` | Stamps of the 3 consecutive frames in which the target sign was read again at the entrance before parking |
| `sensor_check.lidar_range_m` | LiDAR range to the back wall at the sign |
| `sensor_check.camera_range_m` | Camera estimate of the same range. Fused if within 0.3 m of the LiDAR, otherwise the camera alone is used |
| `pose` | Computed parking pose: inside the room, clear of the back wall, door line and side walls, with the heading used to drive in |
| `method` | `lidar_map` = door line found, pose chosen between it and the back wall; `vision_fallback` = no door line, pose at a fixed distance from the sign |
| `measured_pose` | Pose actually reached |

## Summary fields

| Field | Meaning |
|---|---|
| `start_pose` | Start pose (the map origin) |
| `sim_spawn` | SIM only: where `make sim` spawned the robot (`mode`, `seed`, `pose_arena`, `pose_world`); see `START` in the lab README |
| `target_fruit` | Target fruit, from `config/sim_mission.yaml` in SIM or `config/real_mission.yaml` in REAL |
| `explore_s` | Duration of the explore phase |
| `total_s` | Duration of the whole run; `total_s - explore_s` is the park phase |
| `status` | `complete` = parked successfully; `stopped` = did not finish (error or interrupted) |
| `markers` | Final position estimate `xy` of each sign over the whole run, and `observations`, the number of observations behind it (after outlier removal, not the total frame count) |

## Checking a run quickly

1. `status` is `complete`.
2. `entrances` holds all 3 fruits, each with 3 `image_stamps_ns`.
3. `entrances.*.sign_xy` agrees with `markers.*.xy` (usually within a few centimetres).
4. The two ranges in `park.sensor_check` are close.
5. `park.measured_pose` is close to `park.pose`.
6. The number of `stops` and `explore_s` measure exploration efficiency; goals
   repeated in the same area mean the robot revisited it.

One-line summary:

```bash
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status'], d.get('explore_s'), d.get('total_s'), len(d.get('stops', [])), 'stops')" blind/results/<file>.json
```
