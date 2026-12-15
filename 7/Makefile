# settings file: .env (REAL, unchanged); SIM terminals set ENV_FILE=.env.sim
# A sourced network profile owns the ROS settings, including the domain.
ifdef MAS_NETWORK
ENV_FILE := ../network/.env
ARENA ?= real
else
ENV_FILE ?= .env
-include $(ENV_FILE)
endif

# record caller origins before assigning defaults
$(foreach name,ROBOT_NAME ROS_DOMAIN_ID USE_SIM_TIME ROS_LOCALHOST_ONLY GUI ARENA MAP TURTLEBOT3_MODEL CAMERA_TOPIC START SEED BLIND_CONFIG NAV_TUNING CAMERA_FPS MARKERS MARKER_SEED,\
  $(eval ENV_ORIGIN_$(name) := $(origin $(name))))

##@ Variables
## Full robot namespace such as tb_ada
export ROBOT_NAME ?=
## DDS domain assigned by the demonstrator
export ROS_DOMAIN_ID ?=
## Use the simulation clock
export USE_SIM_TIME ?= true
## Keep ROS traffic on this machine
export ROS_LOCALHOST_ONLY ?= 1
## Open the simulator GUI
export GUI ?= true
## practice (twice the lab arena) or real (measured size, real-size Nav2 + blind settings; set it on the robot too)
export ARENA ?= practice
export REAL_MAP ?= custom
ifeq ($(REAL_MAP),official)
ifneq ($(USE_SIM_TIME),false)
$(error REAL_MAP=official requires USE_SIM_TIME=false)
endif
ifneq ($(origin MAP),undefined)
ifneq ($(abspath $(MAP)),$(abspath ../8/maps/physical_arena.yaml))
$(error Conflicting MAP and REAL_MAP=official)
endif
endif
export MAP := ../8/maps/physical_arena.yaml
else ifneq ($(REAL_MAP),custom)
$(error REAL_MAP must be custom or official)
endif
## Map YAML to load (default: the ARENA's map)
export MAP ?= $(if $(or $(filter real,$(ARENA)),$(filter false,$(USE_SIM_TIME))),maps/arena_real.yaml,maps/arena.yaml)
## TurtleBot3 model
export TURTLEBOT3_MODEL ?= burger
## Override the decoded image topic for the camera check
export CAMERA_TOPIC ?=
## SIM spawn: A, random, hidden (no sign in sight) or arena x,y,yaw
export START ?= A
## Seed for START=random or hidden (empty: a new one each launch)
export SEED ?=
## SIM fruit signs: fixed (the arena's task file), random (outer walls, one per room) or a task .yaml file
export MARKERS ?= fixed
## Seed for MARKERS=random (empty: a new one each launch); the map goes to docs/figures/random_markers
export MARKER_SEED ?=
## SIM camera frame rate (the course default is 15; 8 is about what the real robot delivers)
export CAMERA_FPS ?= 8
## Blind-search settings file (empty: blind/config.yaml, or blind/config_real.yaml for ARENA=real)
export BLIND_CONFIG ?=
## Nav2 tuning file (empty: config/nav_tuning.yaml, or config/nav_tuning_real.yaml for ARENA=real)
export NAV_TUNING ?=

# make settings
SHELL := /bin/bash
.DEFAULT_GOAL := help

# configuration: .env, shell, defaults
DEFAULT_VARS := USE_SIM_TIME ROS_LOCALHOST_ONLY GUI ARENA MAP TURTLEBOT3_MODEL START CAMERA_FPS MARKERS
CONFIG_VARS := ROBOT_NAME ROS_DOMAIN_ID $(DEFAULT_VARS) CAMERA_TOPIC SEED BLIND_CONFIG NAV_TUNING MARKER_SEED

# mast-head
COLOUR_RESET  := \033[0m
COLOUR_YELLOW := \033[33m
COLOUR_CYAN   := \033[36m
DISPLAY_GOALS := $(if $(MAKECMDGOALS),$(MAKECMDGOALS),help)
source_of = $(strip $(or \
  $(if $(filter command line,$(origin $(1))),command line),\
  $(if $(filter file,$(ENV_ORIGIN_$(1))),$(ENV_FILE)),\
  $(if $(findstring environment,$(ENV_ORIGIN_$(1))),shell),\
  $(if $(filter $(1),$(DEFAULT_VARS)),Makefile default,unset)))

# commands
PYTHON ?= bash scripts/python.sh
ROS_BASE := source /opt/ros/humble/setup.bash && if [[ -f "$$HOME/turtlebot3_ws/install/local_setup.bash" ]]; then source "$$HOME/turtlebot3_ws/install/local_setup.bash"; fi &&
ROS_OVERLAY := $(ROS_BASE) source ros2_ws/install/setup.bash &&
EXPLORE_DIR := ros2_ws/src/m-explore-ros2
EXPLORE_URL := https://github.com/robo-friends/m-explore-ros2.git
EXPLORE_REV := 326cf8a0b487c34246bb8f3326afbcd69576dc60
EXPLORE_PATCH := $(abspath patches/explore_lite_viewpoints.patch)

.PHONY: mast-head help require-robot require-sim build sim localise mapping nav \
	rviz teleop pose explore mission check check-hardware decode blind blind-test arena bag

mast-head:
	@printf '$(COLOUR_CYAN)==>$(COLOUR_RESET) Lab 7: ArUco Markers and CV\n'
	@printf '$(COLOUR_CYAN)==>$(COLOUR_RESET) Command: $(COLOUR_YELLOW)%s$(COLOUR_RESET)\n' '$(DISPLAY_GOALS)'
	@printf '\n$(COLOUR_CYAN)ROS variables: $(COLOUR_RESET)\n'
	@args=( $(foreach name,$(CONFIG_VARS),"$(name):$(call source_of,$(name))") ); \
	for spec in "$${args[@]}"; do \
		name=$${spec%%:*}; source=$${spec#*:}; \
		printf '  %s: $(COLOUR_YELLOW)%s$(COLOUR_RESET) (source: %s)\n' "$$name" "$${!name:-<unset>}" "$$source"; \
	done
	@printf '\n'

##@ Main commands
help: mast-head ## Show available commands
	@printf '\nUsage: $(COLOUR_YELLOW)make <command> [VARIABLE=value]$(COLOUR_RESET)\n'
	@awk '\
		function row(name, text) { printf "  %-17s %s\n", name, text } \
		FNR == 1 { note = "" } \
		{ sub(/\r$$/, "") } \
		/^##@ / { printf "\n$(COLOUR_CYAN)%s$(COLOUR_RESET)\n", substr($$0, 5); note = ""; next } \
		/^## / { note = substr($$0, 4); next } \
		/^ *((override|export|private)[ \t]+)*[a-zA-Z0-9_.-]+[ \t]*(:|::|:::|[!?+])?=/ { \
			if (note != "") { \
				name = $$0; sub(/^ *((override|export|private)[ \t]+)*/, "", name); \
				sub(/[^a-zA-Z0-9_.-].*$$/, "", name); row(name, note) \
			} \
			note = ""; next \
		} \
		{ note = "" } \
		/^ *[a-zA-Z0-9_.-]+[ \t]*:[^#]* ## / { \
			match($$0, /[a-zA-Z0-9_.-]+/); name = substr($$0, RSTART, RLENGTH); \
			match($$0, / ## /); row(name, substr($$0, RSTART + RLENGTH)) \
		}' $(MAKEFILE_LIST)

build: mast-head ## Build the Humble planner, mission and RViz display
	@$(ROS_BASE) mkdir -p ros2_ws/src && cd ros2_ws && \
	  vcs import src --input ../video.repos && \
	  rosdep install --from-paths ../packages src/encoded_ros_video/{decoding,rviz} --ignore-src -y && \
	  { ros2 pkg prefix ffmpeg_image_transport >/dev/null 2>&1 || \
	    $(if $(filter 0,$(shell id -u)),,sudo) apt-get install -y ros-humble-ffmpeg-image-transport; } && \
	  colcon build --base-paths ../packages src/encoded_ros_video --symlink-install \
	    --packages-up-to planner mission encoded_stream_rviz

##@ Simulation and navigation
sim: ## Start Gazebo in simulation time (START=random or hidden; ARENA=real for the real-size arena; MARKERS=random [MARKER_SEED=n] or MARKERS=<task>.yaml; CAMERA_FPS, default 8)
	@case "$${MARKERS:-fixed}" in fixed|random) ;; \
	  *.yaml) [[ -f "$$MARKERS" ]] || { echo "MARKERS file $$MARKERS not found" >&2; exit 2; };; \
	  *) echo "MARKERS must be fixed, random or a task .yaml file" >&2; exit 2;; esac; \
	if [[ "$$MARKERS" == random ]]; then \
	  python3 scripts/random_markers.py --arena "$$ARENA" $${MARKER_SEED:+--seed "$$MARKER_SEED"} \
	    --task-out "$(CURDIR)/.sim_markers.yaml" || exit 1; \
	fi; \
	$(ROS_BASE) exec ros2 launch ./launch/sim.launch.py "robot_name:=$$ROBOT_NAME" "gui:=$$GUI" \
		"arena:=$$ARENA" "start:=$${START:-A}" $${SEED:+"spawn_seed:=$$SEED"} "camera_fps:=$${CAMERA_FPS:-8}" \
		$$(case "$$MARKERS" in random) echo "task_config:=$(CURDIR)/.sim_markers.yaml";; \
		  *.yaml) echo "task_config:=$$(realpath "$$MARKERS")";; esac)

localise: ## Start the supplied map and AMCL
	@$(ROS_BASE) exec ros2 launch ./launch/amcl.launch.py "robot_name:=$$ROBOT_NAME" "map_file:=$$MAP" "use_sim_time:=$$USE_SIM_TIME" "seed_start:=$$USE_SIM_TIME" "arena:=$$ARENA"

mapping: ## Start RTAB-Map with AMCL stopped (ARENA=real: config/rtabmap_real.yaml keeps walls)
	@$(ROS_BASE) exec ros2 launch ./launch/rtab.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME" "arena:=$$ARENA"

nav: ## Start Nav2 with the custom planner bridge (ARENA=real: config/nav_tuning_real.yaml)
	@$(ROS_OVERLAY) python3 scripts/wait_for_odom_tf.py "$$ROBOT_NAME" && \
		exec ros2 launch ./launch/nav.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME" "arena:=$$ARENA"

rviz: ## Open the map and navigation view
	@$(ROS_OVERLAY) exec ros2 launch ./launch/rviz.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME" "fixed_frame:=map"

teleop: ## Drive the robot after stopping Nav2
	@$(ROS_BASE) exec ros2 run turtlebot3_teleop teleop_keyboard --ros-args -r "cmd_vel:=/$$ROBOT_NAME/cmd_vel"

pose: ## Show the robot's position and heading in the map frame
	@$(ROS_BASE) exec ros2 run tf2_ros tf2_echo map "$$ROBOT_NAME/base_footprint"

explore: ## Fetch explore_lite and run the launch exercise
	@set -e; \
	if [ ! -d "$(EXPLORE_DIR)/.git" ]; then \
		mkdir -p "$(EXPLORE_DIR)"; \
		git -C "$(EXPLORE_DIR)" init -q; \
		git -C "$(EXPLORE_DIR)" remote add origin "$(EXPLORE_URL)"; \
	fi; \
	if [ "$$(git -C "$(EXPLORE_DIR)" rev-parse HEAD 2>/dev/null)" != "$(EXPLORE_REV)" ]; then \
		git -C "$(EXPLORE_DIR)" fetch --depth 1 origin "$(EXPLORE_REV)"; \
		git -C "$(EXPLORE_DIR)" checkout --detach FETCH_HEAD; \
	fi; \
	if ! git -C "$(EXPLORE_DIR)" apply --reverse --check "$(EXPLORE_PATCH)" 2>/dev/null; then \
		git -C "$(EXPLORE_DIR)" apply "$(EXPLORE_PATCH)"; \
	fi
	@$(ROS_BASE) cd ros2_ws && colcon build --symlink-install --packages-up-to explore_lite
	@$(ROS_OVERLAY) exec ros2 launch ./exercises/explore_starter.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME"

##@ Marker reading
mission: ## Run the autonomous marker mission with recorded poses
	@$(ROS_OVERLAY) exec ros2 run mission autonomous_search.py --ros-args \
		-r "__ns:=/$$ROBOT_NAME" -p "robot_name:=$$ROBOT_NAME" -p "use_sim_time:=$$USE_SIM_TIME"

##@ Blind search (Task 3 extension)
decode: ## Decode the camera to ArUco poses on /<robot>/camera/aruco_detections for make blind (OUTPUT=image: video_raw)
	@$(ROS_BASE) exec ros2 launch ./launch/decode.launch.py "robot_name:=$$ROBOT_NAME" "use_sim_time:=$$USE_SIM_TIME" \
		"arena:=$$ARENA" $${BLIND_CONFIG:+"config:=$$BLIND_CONFIG"} $${OUTPUT:+"output:=$$OUTPUT"}

blind: ## Find the signs without a map, read each entrance, park in the target room
	@$(ROS_OVERLAY) exec python3 blind/blind_search.py --arena "$$ARENA" $${BLIND_CONFIG:+--config "$$BLIND_CONFIG"} --ros-args \
		-p "robot_name:=$$ROBOT_NAME" -p "use_sim_time:=$$USE_SIM_TIME"

blind-test: ## Offline checks of the blind-search geometry on the SIM map
	@python3 blind/tests/test_offline.py

##@ Recording
bag: ## Record a rosbag of a run in its own terminal, Ctrl+C to stop (LABEL=name VIDEO=auto, on or off)
	@$(ROS_OVERLAY) exec python3 ../bags/record.py c1 "$(or $(LABEL),run)" --robots "$$ROBOT_NAME" --video "$(or $(VIDEO),auto)"

##@ Arenas
arena: ## Rebuild the ARENA's Gazebo world and map from its config/static JSON
	@python3 scripts/build_arena.py "$$ARENA"

##@ Checks
check-hardware: ## Check the configured TurtleBot is visible
	@$(ROS_BASE) python3 scripts/check_hardware.py "$$ROBOT_NAME"

check: ## Run the Lab 7 preflight for SIM or REAL
	@$(PYTHON) scripts/aruco.py --robot-name "$$ROBOT_NAME" \
		--use-sim-time "$$USE_SIM_TIME" \
		$(if $(strip $(CAMERA_TOPIC)),--image-topic "$$CAMERA_TOPIC" --check,--check-observations)

require-robot:
	@[[ "$$ROBOT_NAME" =~ ^tb_[A-Za-z0-9_]+$$ ]] || { printf 'Set ROBOT_NAME=tb_<NAME> in .env.\n' >&2; exit 2; }
	@[[ "$$ROS_DOMAIN_ID" =~ ^[0-9]+$$ ]] && (( 10#$$ROS_DOMAIN_ID <= 232 )) || { printf 'Set ROS_DOMAIN_ID to the assigned domain (0-232) in .env.\n' >&2; exit 2; }

require-sim:
	@[[ "$$USE_SIM_TIME" == true && "$$ROS_LOCALHOST_ONLY" == 1 ]] || { printf 'For SIM, set USE_SIM_TIME=true and ROS_LOCALHOST_ONLY=1 in .env.\n' >&2; exit 2; }

sim localise mapping nav rviz teleop pose explore decode mission check-hardware check bag: mast-head require-robot
sim: require-sim

ifeq ($(USE_SIM_TIME),true)
mission: require-sim
else ifeq ($(USE_SIM_TIME),false)
mapping nav mission: check-hardware
endif
