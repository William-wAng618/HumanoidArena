#!/usr/bin/env bash
# SONIC teleop pose server (Redis transport only).
#
#   bash run_sonic_teleop_server.sh [pico_server_pose_only args...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}" || exit 1

# This publisher does not run Isaac Sim but it does need the XRoboToolkit SDK, which
# only the GMR environment carries. Resolve it through CONDA_BASE rather than the
# caller's PATH; set PYTHON_BIN to point at another interpreter.
source "${SCRIPT_DIR}/script/common/runtime_paths.sh"   # sets CONDA_BASE
source "${SCRIPT_DIR}/script/common/launch_common.sh"

PYTHON_BIN="${PYTHON_BIN:-${GMR_PYTHON:?GMR environment not found; set GMR_PYTHON or GMR_CONDA_ENV_NAME}}"
echo "[sonic teleop] python=${PYTHON_BIN}"

require_python_module "xrobotoolkit_sdk"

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
