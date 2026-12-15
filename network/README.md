# Lab 7 / 8 networking (Bash, ROS 2 Humble)

Run from the course repository root. Source one profile in **each** terminal.
An active profile takes priority over the lab Makefiles' local .env files.
A fresh terminal without a profile keeps the original Makefile behavior.
Stop existing nodes before switching. After changing middleware on a domain,
run `ros2 daemon stop` in the newly selected environment before using ROS CLI discovery.
The scripts leave running daemons and other terminals alone.

## Setup

Copy `network/.env.example` to `network/.env` once if it doesn't exist.
Keep the file private. It is sourced as trusted Bash and ignored by Git.
Use the allocated simulation domain. For hardware set REAL_DOMAIN and REAL_ROBOTS
(e.g. `REAL_ROBOTS="tb_alpha tb_beta"`) in A B [C] order. All robots must share
one domain with the workstation. Lab 7 uses the first name. Confirm current
addresses, Wi-Fi and whitelist with staff. Set DDS_PROFILE to a matching absolute
Fast DDS XML path or leave it empty for ordinary DDS discovery.

For Zenoh extract the [staff utility](https://github.com/rusty-vibess/mas_staff/releases/tag/turtlebot3-v1.4.0)
as `../RMW_zenoh` beside this repository. Use the official `make install` there
or unpack the Humble APT packages into a workspace overlay as on this machine:

```bash
(
  cd ../RMW_zenoh
  mkdir -p debs
  cd debs
  apt-get download ros-humble-zenoh-cpp-vendor ros-humble-rmw-zenoh-cpp
  for deb in ros-humble-*zenoh*.deb; do dpkg-deb -x "$deb" ../overlay; done
)
```

Set ZENOH_TARGETS in **network/.env** to the comma-separated Pi addresses,
one per name. ZENOH_PORT is the remote TCP port (default 7447).
The wrapper runs the official workstation.py with network/ as its working
directory so the router reads the same file. Leave the Pi drivers to staff.

## Select a mode

```bash
# Local Fast DDS
source network/env_sim.sh
make -C 8 sim

# Hardware Fast DDS in a separate terminal, with matching Pi middleware
source network/env_dds.sh
make -C 7 check-hardware

# Zenoh terminal 1, keep running
./network/start_router.sh

# Zenoh terminal 2
source network/env_zenoh.sh
./network/check_network.sh
make -C 8 check-hardware
```

The network check verifies the middleware and clock settings. Its TCP check
only confirms the local port is open. Lab 8 checks fresh scan, odometry, TF
and the Twist subscriber for every robot using the
[course preflight](https://github.com/adelibasi/COMP0182-Labs-26-27/commit/dca95ac).
Lab 7 checks the first robot. For camera features use `make -C 7 decode`.
The image relay is available for Fast DDS only.

For a two- or three-robot **localisation preview** after selecting hardware:

```bash
cd 8
python3 -m marl_swap.real_run --dry-run --domain "$ROS_DOMAIN_ID" --robots $MAS_ROBOTS
```

This entry point has no movement commands. It runs the hardware check before
localisation. Add `--check-config` for an offline launch preview only.
Use `network/test_profiles.sh` to exercise profile switching and camera relay
selection. Run `network/test_loopback.sh` for a local Zenoh string exchange
on 127.0.0.1:17447 (domain 91). Both tests require a configured network/.env.

## Select the REAL map

Set `REAL_MAP=custom` (default) or `REAL_MAP=official` in `network/.env`.
Source the hardware profile again in every terminal. To override it for a
session, run `export REAL_MAP=official` **after** sourcing the profile in each
terminal. Stop existing localisation, mapping and navigation before switching.
Initialise AMCL again on the selected map. SIM keeps its original geometry.

| Selection | Lab 7 localisation | Lab 8 localisation | Lab 8 planning |
|---|---|---|---|
| custom | 7/maps/arena_real.yaml | 8/maps/arena_real_1cm.yaml | 15 cm grid from the 1 cm map (0.49 x 0.18 m bricks); same cells as SIM |
| official | 8/maps/physical_arena.yaml | 8/maps/physical_arena.yaml | Independent 15 cm grid in official coordinates |

From the repository root after selecting DDS or Zenoh (start the router for Zenoh),
choose one lab at a time. A make argument applies only to that invocation.

```bash
make -C 7 localise REAL_MAP=official
# In a second terminal with the same hardware profile
make -C 7 rviz REAL_MAP=official
```

For Lab 7 fixed missions, record start, view and parking poses separately.
Use `7/config/real_mission.yaml` for custom poses and shared fruit/marker settings.
Use `7/config/official_poses.yaml` for official poses. Unmeasured entries stay
null and fail validation. The blind search uses online mapping as before.

Lab 8 needs two or three assigned names in REAL_ROBOTS and matching router
addresses. Its hardware target starts localisation, RViz and preview only.
It does not move robots. The default planner is CBS + ADG.

```bash
make -C 8 localise REAL_MAP=official
```

For an offline check with example names and no hardware, use the CLI. An explicit
`--map` overrides the environment. The output includes map path and grid statistics.

```bash
cd 8
python3 -m marl_swap.real_run --check-config --domain 116 --robots tb_a tb_b --map official
```

The official PGM and YAML are unchanged from course upstream commit
[70800df](https://github.com/adelibasi/COMP0182-Labs-26-27/commit/70800df).
The lattice in `marl_swap/real_maps.py` was fitted to connect the Lab 9 S1/S2
reference positions while retaining the 17 cm wall clearance and 6 cm start
tolerance. It is built in memory from the raster. Both centres and edges exclude
gray and occupied pixels. The live Nav2 map is checked against its YAML thresholds.
Only use reference poses in their original frame. Verify the arena and live
localisation before interpreting any preview. Saved previews and scenarios
include `map_name`. The existing DQN weights were trained on the custom layout.
