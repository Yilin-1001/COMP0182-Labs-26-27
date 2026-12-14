#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source ./env_zenoh.sh
# workstation.py reads .env in its working directory and resolves its own launcher.
export DISTRO=humble
exec python3 ../../RMW_zenoh/scripts/workstation.py run
