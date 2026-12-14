# Sourced by env_*.sh in Bash. Keep all per-machine settings local.
_mas_profile() {
    local mode=$1 dir prefix rmw domain names profile="" sim=false localhost=0
    local SIM_DOMAIN=39 SIM_ROBOT=tb_3 REAL_DOMAIN="" REAL_ROBOTS="" DDS_PROFILE=""
    local REAL_MAP=custom
    local ZENOH_TARGETS="" ZENOH_PORT=7447
    dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return 1
    if [[ -f $dir/.env ]]; then
        source "$dir/.env" || return 1
    fi
    rmw=rmw_fastrtps_cpp
    domain=$REAL_DOMAIN
    names=$REAL_ROBOTS
    case "$mode" in
        sim) REAL_MAP=custom; domain=$SIM_DOMAIN; names=$SIM_ROBOT; sim=true; localhost=1 ;;
        dds) profile=$DDS_PROFILE ;;
        zenoh) rmw=rmw_zenoh_cpp ;;
        *) return 2 ;;
    esac
    case "$REAL_MAP" in
        custom|official) ;;
        *) echo "REAL_MAP must be custom or official" >&2; return 2 ;;
    esac
    if ! [[ $domain =~ ^(0|[1-9][0-9]{0,2})$ && $domain -le 232 &&
            $names =~ ^tb_[A-Za-z0-9_]+(\ tb_[A-Za-z0-9_]+)*$ ]]; then
        echo "Check $mode domain and robot names in $dir/.env" >&2
        return 2
    fi
    if [[ -n $profile && ! -r $profile ]]; then
        echo "Cannot read DDS_PROFILE: $profile" >&2
        return 2
    fi
    if [[ ${ROS_DISTRO:-} != humble ]]; then
        source /opt/ros/humble/setup.bash || return 1
    fi
    prefix=$(realpath -m "$dir/../../RMW_zenoh/overlay/opt/ros/humble")
    if [[ $mode == zenoh && -f $prefix/lib/librmw_zenoh_cpp.so &&
          :${AMENT_PREFIX_PATH:-}: != *":$prefix:"* ]]; then
        export AMENT_PREFIX_PATH="$prefix:${AMENT_PREFIX_PATH:-}"
        export LD_LIBRARY_PATH="$prefix/lib:$prefix/opt/zenoh_cpp_vendor/lib:${LD_LIBRARY_PATH:-}"
    fi
    RMW_IMPLEMENTATION=$rmw python3 -c 'from rclpy.utilities import get_rmw_implementation_identifier as rmw; print(rmw())' || return 1
    unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE FASTDDS_ENVIRONMENT_FILE SKIP_DEFAULT_XML
    unset ZENOH_CONFIG_OVERRIDE ZENOH_SESSION_CONFIG_URI ZENOH_ROUTER_CONFIG_URI ZENOH_ROUTER_CHECK_ATTEMPTS
    unset ENV_FILE MAP
    declare -gx REAL_MAP="$REAL_MAP"
    if [[ -n $profile ]]; then export FASTRTPS_DEFAULT_PROFILES_FILE=$profile; fi
    export MAS_NETWORK=$mode RMW_IMPLEMENTATION=$rmw ROS_DOMAIN_ID=$domain
    export ROBOT_NAME=${names%% *} MAS_ROBOTS="$names" USE_SIM_TIME=$sim ROS_LOCALHOST_ONLY=$localhost
    echo "MAS $mode domain=$domain map=$REAL_MAP robots=$names"
}
_mas_profile "$1"
