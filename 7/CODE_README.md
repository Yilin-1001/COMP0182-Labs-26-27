# Lab 7

## Camera calibration

Both SIM arenas use the `sim` profile in `config/camera_intrinsics_real.yaml`.
It shares the 720 × 480 calibration of tb_111 through a YAML alias. REAL selects
the profile by robot name. Changing the SIM namespace does not change the lens.

Gazebo renders with the full camera matrix and distortion coefficients.
`scripts/sim_camera_info.py` preserves the Gazebo header and publishes the
calibrated matrices on `camera/camera_info` because the Gazebo Classic plugin
reports one focal length for both axes. The decoder and blind search read the
same profile at startup. Restart SIM, decode and blind after calibration changes.

## Reading distances and angles

The calibrated lens has a horizontal half-angle of about 17.4°. NBV uses
the central 72% of the image angle in the real-size arena and 74% in practice.
Within that window a wall only counts where a whole sign would lie in the image
(`coverage.sign_fits`, from the calibrated lens edges and the sign's side): about
9° left and 8° right at 0.45 m. Marking and view planning use the same test.
Frames taken while turning faster than `camera.coverage_max_turn_radps` mark nothing.
The final heading check allows 0.16 rad (9.2°). A successful pose check still
requires fresh marker readings for confirmation.

The 45° incidence limit measures the angle from the marker normal to the
camera. Entrance candidates stay within 20° of that normal and aim at the sign.
The camera-to-marker range is 0.38–2.8 m in the real-size arena and 0.45–2.9 m
in practice. These are planning and observation filters. Lens calibration alone
does not measure the distance at which the detector can read a sign.

Door offsets are measured from the door line to the robot base. For example,
the real-size 0.26 m offset and 0.78 m sign depth give a head-on lens distance
of 0.26 + 0.78 − 0.075 = 0.965 m. Only visible rays count towards wall coverage.
Uncalibrated robots retain the legacy 60° fallback until a profile is added.

## Next best view

The real-size simulation and REAL read `blind/config_real.yaml`. The larger
practice arena reads `blind/config.yaml`. Set `BLIND_CONFIG` only when testing
an override. Restart `make blind` to reload search settings.

The planner divides weighted gain by `1 + travel_weight * distance_m`.
The door and fallback views count unknown space with `unknown_weight`.
Only the fallback search adds `pocket_wall_weight` for room walls.
Once a room has been looked into through its door, the fallback search places no
more corridor stops for it. Its remaining walls count only for stops inside it.
If a sign is still missing after the first pass, the second pass forgets the
coverage of the rooms and looks through every unconfirmed door again.
Gain thresholds count rays, so tune them together with `coverage.ray_step_deg`
and `coverage.fov_fraction`. The latter also limits the initial scan increment.
At the calibrated HFOV of 34.78°, the real-size arena uses 15 steps of 24°
and practice uses 14 steps of about 25.71°.
A fallback stop uses up only its own heading, so one spot can be used again to
look another way.

When no door is left to look through, the robot turns round once in every room
whose sign is missing (`room_turn` in the config). It drives to the spot with the
lowest costmap cost, then turns in steps of `step_deg`. At each step it stands
still for `dwell_s` and until `min_frames` new frames were taken at rest.
The turn ends as soon as a sign is sighted, or after `max_refused` refusals by
Nav2 in a row. The fallback search takes over afterwards. Set `enabled: false`
to go straight to it. Practice keeps it off.

Readings nearer than `vision.min_distance` or beyond the 45° limit never place a
sign. Three of them send the robot to look at that spot from in front instead.

Run the growing-map check with `ARENA=real python3 blind/tests/test_offline.py SearchTests.test_search_with_a_growing_map`.
Repeat with `ARENA=practice` to check the larger map. The test estimates travel
from straight-line segments between poses and assumes ideal localization.

## File tree

```text
lab_7/
├── README.md                    # Lab worksheet
├── .env.example                 # Per-team lab settings
├── Makefile                     # Lab commands
├── exercises/
│   ├── aruco_reader.py          # Task 1 marker detector
│   ├── autonomous_search.py     # Task 2 mission
│   ├── planner.py               # A* planner reused from Lab 6
│   └── explore_starter.launch.py # Optional Task 3 exploration
├── config/
│   ├── sim_mission.yaml         # SIM target and poses
│   ├── real_mission.yaml        # REAL target, marker key and poses
│   └── static/                  # Supplied lab settings
├── launch/                      # Lab launch files
├── packages/                    # Lab camera, planner and mission code
├── maps/                        # Lab map and arena diagrams
└── tests/                       # Exercise checks
```

## Make commands

Run from your `labs/7` directory on the student computer. Copy `.env.example` to `.env` if needed and enter your allocated `ROBOT_NAME` and `ROS_DOMAIN_ID`. Use `USE_SIM_TIME=true` and `ROS_LOCALHOST_ONLY=1` for SIM. For REAL, set `USE_SIM_TIME=false` and use the demonstrator’s localisation setup.

Run `make help` for the command list. Keep long-running commands in separate terminals.

| Task | Commands |
| --- | --- |
| **1. Read signs and record poses** | In SIM, start `make sim` and `make localise`. Run `make build` once, then start `make rviz` before `make check`. Drive with `make teleop` and use `make pose` at the start, each sign view and each parking spot. |
| **2. Run the mission** | Run `make build`. Return to A on the same map and stop teleop. Keep localisation and the camera running. Start `make nav`, then run `make mission`. |
| **3. Explore (optional)** | In SIM, stop the Task 2 processes and restart `make sim`. Start `make mapping` and `make rviz`. Once the map updates, start `make nav`, then `make explore`. For REAL, follow the supervised Task 3 procedure in `README.md`. |


### Command reference

| Command | Purpose |
| --- | --- |
| `make localise` | Find the robot’s position on the supplied map. |
| `make mapping` | Build a live map for exploration. |
| `make rviz` | View the camera and publish live marker readings. |
| `make check` | Wait for three fresh observations from RViz. |
| `make pose` | Show the map coordinates and heading to record in the mission file. |
| `make nav` | Start Nav2 so it can accept navigation goals. |
| `make mission` | Visit the recorded views and use fresh sign readings to choose a parking goal. |
