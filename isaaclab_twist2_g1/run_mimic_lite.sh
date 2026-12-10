#!/usr/bin/env bash
# MimicLite teleoperation and recording.
#
#   bash run_mimic_lite.sh [sim_main args...]
#
# Every knob below is overridable from the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

ENV_CONFIG_YAML="${ENV_CONFIG_YAML:-${ISAACLAB_ROOT}/tasks/common_env_config/football_single_sonic.yaml}"
TASK_NAME="${TASK_NAME:-}"
RUN_DEVICE="${RUN_DEVICE:-cpu}"
ROBOT_TYPE="${ROBOT_TYPE:-g129}"
ROBOT_COLLIDER_MODE="${ROBOT_COLLIDER_MODE:-box}"
SEED="${SEED:-42}"
ENABLE_CAMERAS="${ENABLE_CAMERAS:-1}"
ENABLE_DEX3_DDS="${ENABLE_DEX3_DDS:-1}"
HEADLESS="${HEADLESS:-0}"
VIEWPORT_CAMERA="${VIEWPORT_CAMERA:-front}"

MIMIC_LITE_REDIS_HOST="${MIMIC_LITE_REDIS_HOST:-localhost}"
MIMIC_LITE_REDIS_PORT="${MIMIC_LITE_REDIS_PORT:-6379}"
MIMIC_LITE_ONNX_PATH="${MIMIC_LITE_ONNX_PATH:-${SCRIPT_DIR}/assets/checkpoints/mimic_lite/policy-xua2csee-4000.onnx}"
MIMIC_LITE_YAML_PATH="${MIMIC_LITE_YAML_PATH:-${SCRIPT_DIR}/assets/checkpoints/mimic_lite/policy-xua2csee-4000.yaml}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-xrobot}"
IMAGE_FPS="${IMAGE_FPS:-30}"
IMAGE_XROBOT_HOST="${IMAGE_XROBOT_HOST:-10.42.0.23}"
IMAGE_XROBOT_PORT="${IMAGE_XROBOT_PORT:-12345}"
IMAGE_XROBOT_BITRATE="${IMAGE_XROBOT_BITRATE:-2097152}"
IMAGE_XROBOT_FFMPEG="${IMAGE_XROBOT_FFMPEG:-/usr/bin/ffmpeg}"

RECORDING_SAVE_DIR="${RECORDING_SAVE_DIR:-$(default_recording_dir mimic_lite)}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
SIM_LOG="${SIM_LOG:-${LOG_DIR}/sim_main_mimic_lite_$(date +%Y%m%d_%H%M%S).log}"

export MIMIC_LITE_DEBUG="${MIMIC_LITE_DEBUG:-1}"
export MIMIC_LITE_LOG_EVERY="${MIMIC_LITE_LOG_EVERY:-50}"
export MIMIC_LITE_RENDER_INTERVAL="${MIMIC_LITE_RENDER_INTERVAL:-1}"
export MIMIC_LITE_STARTUP_BLEND_SEC="${MIMIC_LITE_STARTUP_BLEND_SEC:-0}"
export MIMIC_LITE_ROBOT_CFG="${MIMIC_LITE_ROBOT_CFG:-1}"
export MIMIC_LITE_USE_SELF_TORQUE="${MIMIC_LITE_USE_SELF_TORQUE:-0}"

require_file "MimicLite ONNX" "${MIMIC_LITE_ONNX_PATH}"
require_file "MimicLite YAML" "${MIMIC_LITE_YAML_PATH}"
TASK_NAME="${TASK_NAME:-$(load_task_name_from_yaml "${ENV_CONFIG_YAML}")}"
setup_robot_usd_override
clear_teleop_redis_keys "mimic_lite" "${MIMIC_LITE_REDIS_HOST}" "${MIMIC_LITE_REDIS_PORT}"
mkdir -p "${RECORDING_SAVE_DIR}"

echo "[mimic_lite] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} seed=${SEED}"
echo "[mimic_lite] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[mimic_lite] onnx=${MIMIC_LITE_ONNX_PATH}"
echo "[mimic_lite] yaml=${MIMIC_LITE_YAML_PATH}"
echo "[mimic_lite] recording_save_dir=${RECORDING_SAVE_DIR}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --task "${TASK_NAME}"
  --robot_type "${ROBOT_TYPE}"
  --input_source pico_mimic_lite
  --gmt_backend mimic_lite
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
