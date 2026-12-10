#!/usr/bin/env bash
# Batch-replay MimicLite recordings and re-record them as multicam episodes.
#
#   MIMIC_LITE_SOURCE_ROOT=/path/to/recordings bash run_rerecord_mimic_lite.sh
#   DRY_RUN=1 MIMIC_LITE_SOURCE_ROOT=... bash run_rerecord_mimic_lite.sh
#
# Keeps one worker by default: parallel sims contend for the shared image
# buffers and lose episodes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

MIMIC_LITE_SOURCE_ROOT="${MIMIC_LITE_SOURCE_ROOT:-}"
MIMIC_LITE_PARALLEL_JOBS="${MIMIC_LITE_PARALLEL_JOBS:-1}"
MIMIC_LITE_IMAGE_PORT_BASE="${MIMIC_LITE_IMAGE_PORT_BASE:-6200}"
MIMIC_LITE_IMAGE_XROBOT_PORT_BASE="${MIMIC_LITE_IMAGE_XROBOT_PORT_BASE:-12800}"
MIMIC_LITE_SHM_PREFIX="${MIMIC_LITE_SHM_PREFIX:-isaac_multi_image_shm_mimic_lite}"
MIMIC_LITE_OUTPUT_SUFFIX="${MIMIC_LITE_OUTPUT_SUFFIX:-_multicam_rerecord}"
MIMIC_LITE_SEED="${MIMIC_LITE_SEED:-42}"
MIMIC_LITE_LIMIT="${MIMIC_LITE_LIMIT:-0}"
MIMIC_LITE_TIMEOUT_SECONDS="${MIMIC_LITE_TIMEOUT_SECONDS:-0}"
MIMIC_LITE_TASK_RUNTIME_PROFILE="${MIMIC_LITE_TASK_RUNTIME_PROFILE:-auto}"
DRY_RUN="${DRY_RUN:-0}"

cmd=(
  "${PYTHON_BIN}" -u
  "${SCRIPT_DIR}/tools/data_tools/rerecord_mimic_lite_recordings_to_multicam.py"
)
[[ -n "${MIMIC_LITE_SOURCE_ROOT}" ]] && cmd+=("${MIMIC_LITE_SOURCE_ROOT}")
cmd+=(
  --parallel-jobs "${MIMIC_LITE_PARALLEL_JOBS}"
  --image-port-base "${MIMIC_LITE_IMAGE_PORT_BASE}"
  --image-port-stride 10
  --image-xrobot-port-base "${MIMIC_LITE_IMAGE_XROBOT_PORT_BASE}"
  --image-xrobot-port-stride 10
  --shm-prefix "${MIMIC_LITE_SHM_PREFIX}"
  --output-suffix "${MIMIC_LITE_OUTPUT_SUFFIX}"
  --seed "${MIMIC_LITE_SEED}"
  --limit "${MIMIC_LITE_LIMIT}"
  --timeout-seconds "${MIMIC_LITE_TIMEOUT_SECONDS}"
  --task-runtime-profile "${MIMIC_LITE_TASK_RUNTIME_PROFILE}"
)
[[ "${MIMIC_LITE_DISABLE_WRIST_CAMERAS:-0}" == "1" ]] && cmd+=(--disable-wrist-cameras)
[[ "${MIMIC_LITE_ENABLE_PERSPECTIVE_CAMERA:-0}" == "1" ]] && cmd+=(--enable-perspective-camera)
[[ "${DRY_RUN}" == "1" ]] && cmd+=(--dry-run)
(( $# > 0 )) && cmd+=("$@")

echo "[rerecord_mimic_lite] python=${PYTHON_BIN} source_root=${MIMIC_LITE_SOURCE_ROOT:-<script default>} workers=${MIMIC_LITE_PARALLEL_JOBS}"
echo "[rerecord_mimic_lite] kit=Isaac Sim 5.1 (${ISAACLAB_CONDA_ENV_NAME})"

exec "${cmd[@]}"
