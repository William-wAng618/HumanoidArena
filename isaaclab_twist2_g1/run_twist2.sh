#!/usr/bin/env bash
# TWIST2 teleoperation and recording.
#
#   bash run_twist2.sh [sim_main args...]
#
# Every knob below is overridable from the environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

ENV_CONFIG_YAML="${ENV_CONFIG_YAML:-${ISAACLAB_ROOT}/tasks/common_env_config/opendoor_twist2.yaml}"
TASK_NAME="${TASK_NAME:-}"
RUN_DEVICE="${RUN_DEVICE:-cpu}"
ROBOT_TYPE="${ROBOT_TYPE:-g129}"
ROBOT_COLLIDER_MODE="${ROBOT_COLLIDER_MODE:-box}"
SEED="${SEED:-42}"
ENABLE_CAMERAS="${ENABLE_CAMERAS:-1}"
ENABLE_DEX3_DDS="${ENABLE_DEX3_DDS:-1}"
HEADLESS="${HEADLESS:-0}"
VIEWPORT_CAMERA="${VIEWPORT_CAMERA:-}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-xrobot}"
IMAGE_FPS="${IMAGE_FPS:-30}"
IMAGE_XROBOT_HOST="${IMAGE_XROBOT_HOST:-10.42.0.35}"
IMAGE_XROBOT_PORT="${IMAGE_XROBOT_PORT:-12345}"
# TWIST2 recordings keep a higher bitrate than the SONIC/MimicLite defaults.
IMAGE_XROBOT_BITRATE="${IMAGE_XROBOT_BITRATE:-16777216}"
IMAGE_XROBOT_FFMPEG="${IMAGE_XROBOT_FFMPEG:-/usr/bin/ffmpeg}"

RECORDING_SAVE_DIR="${RECORDING_SAVE_DIR:-$(default_recording_dir twist2)}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
SIM_LOG="${SIM_LOG:-${LOG_DIR}/sim_main_twist2_$(date +%Y%m%d_%H%M%S).log}"

TASK_NAME="${TASK_NAME:-$(load_task_name_from_yaml "${ENV_CONFIG_YAML}")}"
setup_robot_usd_override
# REDIS_HOST belongs to run_sonic_teleop_server.sh; twist2 has no Redis flags of its own.
clear_teleop_redis_keys "twist2" "localhost" "6379"
mkdir -p "${RECORDING_SAVE_DIR}"

echo "[twist2] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} seed=${SEED}"
echo "[twist2] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[twist2] recording_save_dir=${RECORDING_SAVE_DIR}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --task "${TASK_NAME}"
  --robot_type "${ROBOT_TYPE}"
  --input_source pico_twist2
  --gmt_backend twist2
  --recording_save_dir "${RECORDING_SAVE_DIR}"
  --seed "${SEED}"
)
append_image_stream_args cmd
append_common_sim_flags cmd
(( $# > 0 )) && cmd+=("$@")

run_sim_command "${SIM_LOG}" cmd
