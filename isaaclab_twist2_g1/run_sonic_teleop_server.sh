#!/usr/bin/env bash
# SONIC teleop pose server (Redis transport only).
#
#   bash run_sonic_teleop_server.sh [pico_server_pose_only args...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"

for arg in "$@"; do
  case "${arg}" in
    --transport|--port|--zmq_host|--zmq_port|--zmq*)
      echo "run_sonic_teleop_server.sh is Redis-only; remove the deprecated ZMQ option: ${arg}" >&2
      exit 1
      ;;
  esac
done

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/pico_server/pico_server_pose_only.py" \
  --redis_host "${REDIS_HOST}" \
  --redis_port "${REDIS_PORT}" \
  "$@"
