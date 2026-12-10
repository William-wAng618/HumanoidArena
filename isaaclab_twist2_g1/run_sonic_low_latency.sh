#!/usr/bin/env bash
# SONIC low-latency teleoperation and recording.
#
#   bash run_sonic_low_latency.sh [sim_main args...]
#
# Every knob below is overridable from the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

ENV_CONFIG_YAML="${ENV_CONFIG_YAML:-${ISAACLAB_ROOT}/tasks/common_env_config/boxing_bag_sonic.yaml}"
TASK_NAME="${TASK_NAME:-}"
RUN_DEVICE="${RUN_DEVICE:-cpu}"
ROBOT_TYPE="${ROBOT_TYPE:-g129}"
ROBOT_COLLIDER_MODE="${ROBOT_COLLIDER_MODE:-box}"
SEED="${SEED:-42}"
ENABLE_CAMERAS="${ENABLE_CAMERAS:-1}"
ENABLE_DEX3_DDS="${ENABLE_DEX3_DDS:-1}"
HEADLESS="${HEADLESS:-0}"
VIEWPORT_CAMERA="${VIEWPORT_CAMERA:-}"

SONIC_REDIS_HOST="${SONIC_REDIS_HOST:-localhost}"
SONIC_REDIS_PORT="${SONIC_REDIS_PORT:-6379}"
SONIC_ENCODER_PATH="${SONIC_ENCODER_PATH:-${SONIC_LOW_LATENCY_POLICY_ROOT}/model_encoder.onnx}"
SONIC_DECODER_PATH="${SONIC_DECODER_PATH:-${SONIC_LOW_LATENCY_POLICY_ROOT}/model_decoder.onnx}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-xrobot}"
IMAGE_FPS="${IMAGE_FPS:-30}"
IMAGE_XROBOT_HOST="${IMAGE_XROBOT_HOST:-10.42.0.35}"
IMAGE_XROBOT_PORT="${IMAGE_XROBOT_PORT:-12345}"
IMAGE_XROBOT_BITRATE="${IMAGE_XROBOT_BITRATE:-2097152}"
IMAGE_XROBOT_FFMPEG="${IMAGE_XROBOT_FFMPEG:-/usr/bin/ffmpeg}"

RECORDING_SAVE_DIR="${RECORDING_SAVE_DIR:-$(default_recording_dir sonic_low_latency)}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
SIM_LOG="${SIM_LOG:-${LOG_DIR}/sim_main_low_latency_$(date +%Y%m%d_%H%M%S).log}"

require_file "SONIC low-latency encoder" "${SONIC_ENCODER_PATH}"
require_file "SONIC low-latency decoder" "${SONIC_DECODER_PATH}"
TASK_NAME="${TASK_NAME:-$(load_task_name_from_yaml "${ENV_CONFIG_YAML}")}"
setup_robot_usd_override
clear_teleop_redis_keys "sonic_low_latency" "${SONIC_REDIS_HOST}" "${SONIC_REDIS_PORT}"
mkdir -p "${RECORDING_SAVE_DIR}"

echo "[sonic_low_latency] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} seed=${SEED}"
echo "[sonic_low_latency] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[sonic_low_latency] encoder=${SONIC_ENCODER_PATH}"
echo "[sonic_low_latency] decoder=${SONIC_DECODER_PATH}"
echo "[sonic_low_latency] recording_save_dir=${RECORDING_SAVE_DIR}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --task "${TASK_NAME}"
  --robot_type "${ROBOT_TYPE}"
  --input_source pico_sonic
  --gmt_backend sonic_low_latency
  --sonic_pose_source redis
  --sonic_redis_host "${SONIC_REDIS_HOST}"
  --sonic_redis_port "${SONIC_REDIS_PORT}"
  --sonic_encoder_path "${SONIC_ENCODER_PATH}"
  --sonic_decoder_path "${SONIC_DECODER_PATH}"
  --recording_save_dir "${RECORDING_SAVE_DIR}"
  --seed "${SEED}"
)
append_image_stream_args cmd
append_common_sim_flags cmd
(( $# > 0 )) && cmd+=("$@")

run_sim_command "${SIM_LOG}" cmd
