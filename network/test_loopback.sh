#!/usr/bin/env bash
# Run in a fresh shell. Use an isolated router and two separate ROS processes.
set -e
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source ./env_zenoh.sh
export ROS_LOG_DIR=$(mktemp -d) ROS_DOMAIN_ID=91
export ZENOH_CONFIG_OVERRIDE='listen/endpoints=["tcp/127.0.0.1:17447"];scouting/multicast/enabled=false'
bash ../../RMW_zenoh/scripts/zenoh_router.sh "$(ros2 pkg prefix rmw_zenoh_cpp)/lib/rmw_zenoh_cpp/rmw_zenohd" >"$ROS_LOG_DIR/router.log" 2>&1 &
router=$!
trap 'kill "$router" ${publisher:-} 2>/dev/null || true; wait || true' EXIT
sleep 1
if ! kill -0 "$router"; then cat "$ROS_LOG_DIR/router.log"; exit 1; fi
export ZENOH_CONFIG_OVERRIDE='connect/endpoints=["tcp/127.0.0.1:17447"];listen/endpoints=["tcp/127.0.0.1:0"];scouting/multicast/enabled=false'
topic="/mas_loopback_$$"
timeout 15 ros2 topic pub -r 4 "$topic" std_msgs/msg/String "{data: hello}" >"$ROS_LOG_DIR/pub.log" &
publisher=$!
timeout 12 ros2 topic echo --once "$topic" std_msgs/msg/String | grep 'data: hello'
