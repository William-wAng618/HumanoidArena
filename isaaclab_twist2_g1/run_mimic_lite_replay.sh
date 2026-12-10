#!/usr/bin/env bash
# Replay a recorded MimicLite episode in the local simulator.
#
#   REPLAY_FILE=/path/to/episode.npz bash run_mimic_lite_replay.sh [sim_main args...]
#
# Recording during replay is opt-in so the default stays a pure replay.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

REPLAY_FILE="${REPLAY_FILE:-}"
REPLAY_MODE="${REPLAY_MODE:-direct_replay}"
REPLAY_LOOP="${REPLAY_LOOP:-0}"
RECORD_DURING_REPLAY="${RECORD_DURING_REPLAY:-0}"
EXIT_WHEN_REPLAY_COMPLETE="${EXIT_WHEN_REPLAY_COMPLETE:-1}"
TASK_NAME="${TASK_NAME:-}"
ENV_CONFIG_YAML="${ENV_CONFIG_YAML:-}"

RUN_DEVICE="${RUN_DEVICE:-cpu}"
ROBOT_TYPE="${ROBOT_TYPE:-g129}"
ROBOT_COLLIDER_MODE="${ROBOT_COLLIDER_MODE:-box}"
ENABLE_CAMERAS="${ENABLE_CAMERAS:-1}"
ENABLE_DEX3_DDS="${ENABLE_DEX3_DDS:-1}"
HEADLESS="${HEADLESS:-0}"
VIEWPORT_CAMERA="${VIEWPORT_CAMERA:-front}"
SEED="${SEED:-42}"

MIMIC_LITE_REDIS_HOST="${MIMIC_LITE_REDIS_HOST:-localhost}"
MIMIC_LITE_REDIS_PORT="${MIMIC_LITE_REDIS_PORT:-6379}"
MIMIC_LITE_ONNX_PATH="${MIMIC_LITE_ONNX_PATH:-${SCRIPT_DIR}/assets/checkpoints/mimic_lite/policy-xua2csee-4000.onnx}"
MIMIC_LITE_YAML_PATH="${MIMIC_LITE_YAML_PATH:-${SCRIPT_DIR}/assets/checkpoints/mimic_lite/policy-xua2csee-4000.yaml}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-xrobot}"
IMAGE_FPS="${IMAGE_FPS:-30}"
IMAGE_XROBOT_HOST="${IMAGE_XROBOT_HOST:-10.42.0.23}"
RECORDING_SAVE_DIR="${RECORDING_SAVE_DIR:-$(default_recording_dir mimic_lite_replay_rerecord)}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
SIM_LOG="${SIM_LOG:-${LOG_DIR}/sim_main_mimic_lite_replay_$(date +%Y%m%d_%H%M%S).log}"

export MIMIC_LITE_DEBUG="${MIMIC_LITE_DEBUG:-1}"
export MIMIC_LITE_LOG_EVERY="${MIMIC_LITE_LOG_EVERY:-50}"
export MIMIC_LITE_RENDER_INTERVAL="${MIMIC_LITE_RENDER_INTERVAL:-1}"
export MIMIC_LITE_STARTUP_BLEND_SEC="${MIMIC_LITE_STARTUP_BLEND_SEC:-0}"
export MIMIC_LITE_ROBOT_CFG="${MIMIC_LITE_ROBOT_CFG:-1}"
export MIMIC_LITE_USE_SELF_TORQUE="${MIMIC_LITE_USE_SELF_TORQUE:-0}"

if [[ -z "${REPLAY_FILE}" ]]; then
  echo "Usage: REPLAY_FILE=/path/to/episode.npz bash $0 [sim_main args...]" >&2
  exit 1
fi
require_file "replay file" "${REPLAY_FILE}"
require_file "MimicLite ONNX" "${MIMIC_LITE_ONNX_PATH}"
require_file "MimicLite YAML" "${MIMIC_LITE_YAML_PATH}"
validate_replay_mode "${REPLAY_MODE}"

REPLAY_FILE="$(realpath "${REPLAY_FILE}")"
TASK_NAME="${TASK_NAME:-$(read_task_name_from_npz "${REPLAY_FILE}")}"
if [[ -z "${ENV_CONFIG_YAML}" ]]; then
  if ! ENV_CONFIG_YAML="$(resolve_env_config_yaml_for_task "${TASK_NAME}" "sonic")"; then
    echo "Error: cannot infer the MimicLite env config for task '${TASK_NAME}'. Set ENV_CONFIG_YAML explicitly." >&2
    exit 1
  fi
fi
setup_robot_usd_override
mkdir -p "${RECORDING_SAVE_DIR}"

echo "[mimic_lite replay] file=${REPLAY_FILE} mode=${REPLAY_MODE} loop=${REPLAY_LOOP} record=${RECORD_DURING_REPLAY}"
echo "[mimic_lite replay] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} seed=${SEED}"
echo "[mimic_lite replay] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[mimic_lite replay] recording_save_dir=${RECORDING_SAVE_DIR}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --task "${TASK_NAME}"
  --robot_type "${ROBOT_TYPE}"
  --input_source replay
  --gmt_backend mimic_lite
  --replay_file "${REPLAY_FILE}"
  --replay_mode "${REPLAY_MODE}"
  --mimic_lite_redis_host "${MIMIC_LITE_REDIS_HOST}"
  --mimic_lite_redis_port "${MIMIC_LITE_REDIS_PORT}"
  --mimic_lite_onnx_path "${MIMIC_LITE_ONNX_PATH}"
  --mimic_lite_yaml_path "${MIMIC_LITE_YAML_PATH}"
  --recording_save_dir "${RECORDING_SAVE_DIR}"
  --seed "${SEED}"
)
append_image_stream_args cmd
append_common_sim_flags cmd
(( $# > 0 )) && cmd+=("$@")

run_sim_command "${SIM_LOG}" cmd
