#!/usr/bin/env bash
# TWIST2/GMR teleop server.
#
#   bash run_twist2_teleop_server.sh [twist2_teleop_server args...]
#
# Runs under the GMR conda env, which is separate from the IsaacLab env.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/runtime_paths.sh"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
cd "${SCRIPT_DIR}" || exit 1

REDIS_IP="${REDIS_IP:-localhost}"
ACTUAL_HUMAN_HEIGHT="${ACTUAL_HUMAN_HEIGHT:-1.76}"
TARGET_FPS="${TARGET_FPS:-100}"
GMR_ROOT="${GMR_ROOT:-${HUMANOIDARENA_ROOT}/GMR}"
GMR_CONDA_ENV_NAME="${GMR_CONDA_ENV_NAME:-gmr}"

GMR_PYTHON="${GMR_PYTHON:?GMR environment not found; set GMR_PYTHON or GMR_CONDA_ENV_NAME}"

if [[ ! -x "${GMR_PYTHON}" ]]; then
  echo "Error: GMR Python not found or not executable: ${GMR_PYTHON}" >&2
  echo "Set GMR_PYTHON=/path/to/python to override." >&2
  exit 1
fi

require_python_module "xrobotoolkit_sdk" "${GMR_PYTHON}"

if [[ -d "${GMR_ROOT}/general_motion_retargeting" ]]; then
  export GMR_ROOT
  export PYTHONPATH="${GMR_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

echo "[twist2 teleop] python=${GMR_PYTHON}"
exec "${GMR_PYTHON}" "${SCRIPT_DIR}/pico_server/twist2_teleop_server.py" \
  --robot unitree_g1 \
  --actual_human_height "${ACTUAL_HUMAN_HEIGHT}" \
  --redis_ip "${REDIS_IP}" \
  --target_fps "${TARGET_FPS}" \
  --measure_fps 1 \
  "$@"
