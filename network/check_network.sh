#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
: "${MAS_NETWORK:?Source a network/env_*.sh profile first}"
python3 - <<'PY'
import os
from rclpy.utilities import get_rmw_implementation_identifier
env = os.environ
mode = env["MAS_NETWORK"]
expected = "rmw_zenoh_cpp" if mode == "zenoh" else "rmw_fastrtps_cpp"
actual = get_rmw_implementation_identifier()
if actual != expected:
    raise SystemExit(f"Expected {expected}, got {actual}")
if (env["USE_SIM_TIME"], env["ROS_LOCALHOST_ONLY"]) != (
    ("true", "1") if mode == "sim" else ("false", "0")
):
    raise SystemExit("Profile and ROS clock or localhost settings disagree")
print(f"{mode}: {actual}, domain {env['ROS_DOMAIN_ID']}, robots {env['MAS_ROBOTS']}")
PY
if [[ $MAS_NETWORK == zenoh ]]; then
    python3 - <<'PY'
import socket
try:
    with socket.create_connection(("127.0.0.1", 7447), timeout=1):
        print("Local router TCP port 7447 is open")
except OSError as exc:
    raise SystemExit(f"Local router unavailable ({exc}). Start network/start_router.sh")
PY
fi
