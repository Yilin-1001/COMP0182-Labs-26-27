#!/usr/bin/env bash
# Interactive only. Start the lab Zenoh router separately if it isn't already running.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
source ../network/env_zenoh.sh
source ros2_ws/install/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
read -ra robots <<< "$MAS_ROBOTS"
exec python3 -u -m marl_swap.real_run --method dqn --domain "$ROS_DOMAIN_ID" \
    --robots "${robots[@]}" --execute-dqn "$@"
