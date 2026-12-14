#!/usr/bin/env bash
# ROS Humble and both RMWs required. No discovery, network or robot required.
set -e
cd "$(dirname "$0")/.."
export FASTDDS_DEFAULT_PROFILES_FILE=/stale.xml ENV_FILE=.env.real
source network/env_zenoh.sh
[[ $RMW_IMPLEMENTATION == rmw_zenoh_cpp && -z ${FASTDDS_DEFAULT_PROFILES_FILE:-} ]]
[[ -z ${FASTRTPS_DEFAULT_PROFILES_FILE:-} && $ROS_LOCALHOST_ONLY == 0 ]]
for lab in 7 8; do
    make -s -C "$lab" --eval='check-profile: ; @test "$$RMW_IMPLEMENTATION" = rmw_zenoh_cpp && test "$$USE_SIM_TIME" = false && test -z "$$FASTRTPS_DEFAULT_PROFILES_FILE"' check-profile
done
for lab in 7 8; do
    for selection in custom official; do
        map=$(make -s -C "$lab" REAL_MAP="$selection" --eval='show-map: ; @test -r "$(MAP)" && realpath "$(MAP)"' show-map)
        if [[ $selection == official ]]; then
            [[ $map == "$PWD/8/maps/physical_arena.yaml" ]]
        else
            [[ $map == "$PWD/$lab/maps/arena_real"* ]]
        fi
    done
done
export ZENOH_CONFIG_OVERRIDE=stale
source network/env_dds.sh
[[ -z ${ZENOH_CONFIG_OVERRIDE:-} && $RMW_IMPLEMENTATION == rmw_fastrtps_cpp ]]
network/check_network.sh
source network/env_sim.sh
[[ -z ${FASTRTPS_DEFAULT_PROFILES_FILE:-} && $ROS_LOCALHOST_ONLY == 1 ]]
network/check_network.sh
make -s -C 7 require-sim
make -s -C 8 require-sim
if make -s -C 8 check-hardware 2>/dev/null; then exit 1; fi

export ROS_LOG_DIR=$(mktemp -d)
python3 - <<'PY'
import os
import runpy
from launch import LaunchContext
from launch.actions import ExecuteProcess
actions = runpy.run_path("7/launch/decode.launch.py")["_actions"]
context = LaunchContext()
context.launch_configurations.update(robot_name="tb_test", output="image", camera_tf="false",
                                     use_sim_time="false", camera_relay="auto")
os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = "/example.xml"
for rmw, relay in (("rmw_fastrtps_cpp", True), ("rmw_zenoh_cpp", False)):
    os.environ["RMW_IMPLEMENTATION"] = rmw
    assert any(isinstance(a, ExecuteProcess) for a in actions(context)) == relay
PY
