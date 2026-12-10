#!/usr/bin/env bash
# SONIC joint-29 teleoperation and recording.
#
#   VISION_RANDOMIZATION=1 bash run_sonic_joint29.sh [sim_main args...]
#
# Every knob below is overridable from the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

VISION_RANDOMIZATION="${VISION_RANDOMIZATION:-0}"
if [[ "${VISION_RANDOMIZATION}" == "1" ]]; then
  DEFAULT_ENV_CONFIG_YAML="tasks/common_test_config/vision/vision_navi_sonic_test.yaml"
else
  DEFAULT_ENV_CONFIG_YAML="tasks/common_env_config/opendoor_sonic.yaml"
fi

ENV_CONFIG_YAML="${ENV_CONFIG_YAML:-${DEFAULT_ENV_CONFIG_YAML}}"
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
SONIC_ENCODER_PATH="${SONIC_ENCODER_PATH:-${SONIC_POLICY_ROOT}/model_encoder.onnx}"
SONIC_DECODER_PATH="${SONIC_DECODER_PATH:-${SONIC_POLICY_ROOT}/model_decoder.onnx}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-xrobot}"
IMAGE_FPS="${IMAGE_FPS:-30}"
# The joint-29 rig streams to a different Pico host than the other SONIC routes.
IMAGE_XROBOT_HOST="${IMAGE_XROBOT_HOST:-192.168.100.87}"
IMAGE_XROBOT_PORT="${IMAGE_XROBOT_PORT:-12345}"
IMAGE_XROBOT_BITRATE="${IMAGE_XROBOT_BITRATE:-2097152}"
IMAGE_XROBOT_FFMPEG="${IMAGE_XROBOT_FFMPEG:-/usr/bin/ffmpeg}"

RECORDING_SAVE_DIR="${RECORDING_SAVE_DIR:-$(default_recording_dir sonic_joint29)}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
SIM_LOG="${SIM_LOG:-${LOG_DIR}/sim_main_joint29_$(date +%Y%m%d_%H%M%S).log}"

require_file "SONIC encoder" "${SONIC_ENCODER_PATH}"
require_file "SONIC decoder" "${SONIC_DECODER_PATH}"
TASK_NAME="${TASK_NAME:-$(load_task_name_from_yaml "${ENV_CONFIG_YAML}")}"
setup_robot_usd_override
clear_teleop_redis_keys "sonic_joint29" "${SONIC_REDIS_HOST}" "${SONIC_REDIS_PORT}"
mkdir -p "${RECORDING_SAVE_DIR}"

echo "[sonic_joint29] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} vision_rand=${VISION_RANDOMIZATION} seed=${SEED}"
echo "[sonic_joint29] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[sonic_joint29] encoder=${SONIC_ENCODER_PATH}"
echo "[sonic_joint29] decoder=${SONIC_DECODER_PATH}"
echo "[sonic_joint29] recording_save_dir=${RECORDING_SAVE_DIR}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --task "${TASK_NAME}"
  --robot_type "${ROBOT_TYPE}"
  --input_source pico_twist2
  --gmt_backend sonic_joint29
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
