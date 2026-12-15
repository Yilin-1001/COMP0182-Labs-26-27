#!/usr/bin/env bash
# Replay a recording on this machine only: bags/play.sh bags/data/<recording> [ros2 bag play options]
# A bag holds /<robot>/cmd_vel. Played on the robots' domain it would DRIVE them, so this always
# uses the local simulation profile, whatever the terminal had sourced.
set -e
bag=$(realpath "${1:?Give a recording, e.g. bags/data/c2_swap_run1_20261216_101500}")
shift
[[ -d $bag/bag ]] && bag=$bag/bag
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/network/env_sim.sh"
[[ $ROS_LOCALHOST_ONLY == 1 && $RMW_IMPLEMENTATION == rmw_fastrtps_cpp ]]
for lab in 7 8; do
    if [[ -f $root/$lab/ros2_ws/install/local_setup.bash ]]; then source "$root/$lab/ros2_ws/install/local_setup.bash"; fi
done
exec ros2 bag play --clock 50 "$bag" "$@"
