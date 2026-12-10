#!/usr/bin/env bash
# Batch-replay recordings and re-record them as multicam episodes.
#
#   bash run_rerecord.sh [rerecord args...]
#
# twist2 and sonic run concurrently by default; set SEQUENTIAL=1 to run them
# one after the other. The previous launcher started two sims per backend,
# which raced on shared memory and dropped episodes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

RUN_TWIST2="${RUN_TWIST2:-1}"
RUN_SONIC="${RUN_SONIC:-1}"
SEQUENTIAL="${SEQUENTIAL:-0}"

# One sim at a time: parallel workers contend for the shared image buffers and
# 2 GB of episode data per worker.
TWIST2_PARALLEL_JOBS="${TWIST2_PARALLEL_JOBS:-1}"
SONIC_PARALLEL_JOBS="${SONIC_PARALLEL_JOBS:-1}"
TWIST2_INPUT_ROOT="${TWIST2_INPUT_ROOT:-}"
SONIC_SOURCE_ROOT="${SONIC_SOURCE_ROOT:-}"

IMAGE_PORT_STRIDE="${IMAGE_PORT_STRIDE:-10}"
IMAGE_XROBOT_PORT_STRIDE="${IMAGE_XROBOT_PORT_STRIDE:-10}"
TWIST2_IMAGE_PORT_BASE="${TWIST2_IMAGE_PORT_BASE:-5600}"
SONIC_IMAGE_PORT_BASE="${SONIC_IMAGE_PORT_BASE:-5800}"
TWIST2_IMAGE_XROBOT_PORT_BASE="${TWIST2_IMAGE_XROBOT_PORT_BASE:-12400}"
SONIC_IMAGE_XROBOT_PORT_BASE="${SONIC_IMAGE_XROBOT_PORT_BASE:-12600}"
TWIST2_SHM_PREFIX="${TWIST2_SHM_PREFIX:-isaac_multi_image_shm_twist2}"
SONIC_SHM_PREFIX="${SONIC_SHM_PREFIX:-isaac_multi_image_shm_sonic}"

if [[ "${RUN_TWIST2}" != "1" && "${RUN_SONIC}" != "1" ]]; then
  echo "Nothing to run: RUN_TWIST2=${RUN_TWIST2} RUN_SONIC=${RUN_SONIC}" >&2
  exit 1
fi

user_args=("$@")
declare -a child_pids=()
cleanup() {
  for pid in "${child_pids[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup INT TERM

run_backend() {
  local script_rel="$1"
  local input_root="$2"
  local jobs="$3"
  local port_base="$4"
  local xrobot_base="$5"
  local shm_prefix="$6"

  local -a cmd=("${PYTHON_BIN}" -u "${SCRIPT_DIR}/${script_rel}")
  [[ -n "${input_root}" ]] && cmd+=("${input_root}")
  cmd+=(
    --parallel-jobs "${jobs}"
    --image-port-base "${port_base}"
    --image-port-stride "${IMAGE_PORT_STRIDE}"
    --image-xrobot-port-base "${xrobot_base}"
    --image-xrobot-port-stride "${IMAGE_XROBOT_PORT_STRIDE}"
    --shm-prefix "${shm_prefix}"
  )
  "${cmd[@]}" "${user_args[@]}"
}

echo "[run_rerecord] python=${PYTHON_BIN} sequential=${SEQUENTIAL}"
echo "[run_rerecord] twist2 enabled=${RUN_TWIST2} root=${TWIST2_INPUT_ROOT:-<script default>} jobs=${TWIST2_PARALLEL_JOBS}"
echo "[run_rerecord] sonic  enabled=${RUN_SONIC} root=${SONIC_SOURCE_ROOT:-<script default>} jobs=${SONIC_PARALLEL_JOBS}"

if [[ "${SEQUENTIAL}" == "1" ]]; then
  if [[ "${RUN_TWIST2}" == "1" ]]; then
    run_backend "tools/data_tools/rerecord_twist2_recordings_to_multicam.py" \
      "${TWIST2_INPUT_ROOT}" "${TWIST2_PARALLEL_JOBS}" \
      "${TWIST2_IMAGE_PORT_BASE}" "${TWIST2_IMAGE_XROBOT_PORT_BASE}" "${TWIST2_SHM_PREFIX}"
  fi
  if [[ "${RUN_SONIC}" == "1" ]]; then
    run_backend "tools/data_tools/rerecord_sonic_recordings_to_multicam.py" \
      "${SONIC_SOURCE_ROOT}" "${SONIC_PARALLEL_JOBS}" \
      "${SONIC_IMAGE_PORT_BASE}" "${SONIC_IMAGE_XROBOT_PORT_BASE}" "${SONIC_SHM_PREFIX}"
  fi
  exit 0
fi

twist2_pid=""
sonic_pid=""
if [[ "${RUN_TWIST2}" == "1" ]]; then
  run_backend "tools/data_tools/rerecord_twist2_recordings_to_multicam.py" \
    "${TWIST2_INPUT_ROOT}" "${TWIST2_PARALLEL_JOBS}" \
    "${TWIST2_IMAGE_PORT_BASE}" "${TWIST2_IMAGE_XROBOT_PORT_BASE}" "${TWIST2_SHM_PREFIX}" &
  twist2_pid=$!
  child_pids+=("${twist2_pid}")
fi
if [[ "${RUN_SONIC}" == "1" ]]; then
  run_backend "tools/data_tools/rerecord_sonic_recordings_to_multicam.py" \
    "${SONIC_SOURCE_ROOT}" "${SONIC_PARALLEL_JOBS}" \
    "${SONIC_IMAGE_PORT_BASE}" "${SONIC_IMAGE_XROBOT_PORT_BASE}" "${SONIC_SHM_PREFIX}" &
  sonic_pid=$!
  child_pids+=("${sonic_pid}")
fi

rc=0
[[ -n "${twist2_pid}" ]] && { wait "${twist2_pid}" || rc=$?; }
[[ -n "${sonic_pid}" ]] && { wait "${sonic_pid}" || rc=$?; }
exit "${rc}"
