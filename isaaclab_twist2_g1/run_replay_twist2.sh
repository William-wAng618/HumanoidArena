#!/usr/bin/env bash
# Replay a recorded TWIST2 episode in the local simulator.
#
#   REPLAY_FILE=/path/to/episode.npz bash run_replay_twist2.sh [sim_main args...]
#
# The task id and env config are inferred from the npz when not given.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

REPLAY_FILE="${REPLAY_FILE:-}"
REPLAY_MODE="${REPLAY_MODE:-direct}"
REPLAY_LOOP="${REPLAY_LOOP:-0}"
TASK_NAME="${TASK_NAME:-}"
ENV_CONFIG_YAML="${ENV_CONFIG_YAML:-}"

RUN_DEVICE="${RUN_DEVICE:-cpu}"
ROBOT_TYPE="${ROBOT_TYPE:-g129}"
ROBOT_COLLIDER_MODE="${ROBOT_COLLIDER_MODE:-box}"
ENABLE_CAMERAS="${ENABLE_CAMERAS:-1}"
ENABLE_WRIST_CAMERAS="${ENABLE_WRIST_CAMERAS:-0}"
ENABLE_DEX3_DDS="${ENABLE_DEX3_DDS:-1}"
HEADLESS="${HEADLESS:-0}"
EXIT_WHEN_REPLAY_COMPLETE="${EXIT_WHEN_REPLAY_COMPLETE:-0}"
RECORD_DURING_REPLAY="${RECORD_DURING_REPLAY:-0}"
MODEL_PATH="${MODEL_PATH:-${TWIST2_ROOT}/assets/ckpts/twist2_1017_20k.onnx}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-zmq}"
IMAGE_FPS="${IMAGE_FPS:-30}"
LEFT_WRIST_CAMERA_PORT="${LEFT_WRIST_CAMERA_PORT:-5557}"
RIGHT_WRIST_CAMERA_PORT="${RIGHT_WRIST_CAMERA_PORT:-5558}"
STATS_INTERVAL="${STATS_INTERVAL:-10.0}"
STEP_HZ="${STEP_HZ:-50}"
VIDEO_FPS="${VIDEO_FPS:-30}"
SEED="${SEED:-42}"
SIM_LOG="${SIM_LOG:-}"

if [[ -z "${REPLAY_FILE}" ]]; then
  echo "Usage: REPLAY_FILE=/path/to/episode.npz bash $0 [sim_main args...]" >&2
  exit 1
fi
require_file "replay file" "${REPLAY_FILE}"
validate_replay_mode "${REPLAY_MODE}"
if [[ "${REPLAY_MODE}" == inference* ]]; then
  require_file "TWIST2 model" "${MODEL_PATH}"
fi

REPLAY_FILE="$(realpath "${REPLAY_FILE}")"
TASK_NAME="${TASK_NAME:-$(read_task_name_from_npz "${REPLAY_FILE}")}"
if [[ -z "${ENV_CONFIG_YAML}" ]]; then
  if ! ENV_CONFIG_YAML="$(resolve_env_config_yaml_for_task "${TASK_NAME}" "twist2")"; then
    echo "Error: cannot infer the TWIST2 env config for task '${TASK_NAME}'. Set ENV_CONFIG_YAML explicitly." >&2
    exit 1
  fi
fi
setup_robot_usd_override

echo "[twist2 replay] file=${REPLAY_FILE} mode=${REPLAY_MODE} loop=${REPLAY_LOOP}"
echo "[twist2 replay] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} seed=${SEED}"
echo "[twist2 replay] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[twist2 replay] model=${MODEL_PATH}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --task "${TASK_NAME}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --robot_type "${ROBOT_TYPE}"
  --input_source replay
  --gmt_backend twist2
  --replay_file "${REPLAY_FILE}"
  --replay_mode "${REPLAY_MODE}"
  --model_path "${MODEL_PATH}"
  --stats_interval "${STATS_INTERVAL}"
  --step_hz "${STEP_HZ}"
  --video_fps "${VIDEO_FPS}"
  --seed "${SEED}"
)
append_image_stream_args cmd
append_common_sim_flags cmd
(( $# > 0 )) && cmd+=("$@")

run_sim_command "${SIM_LOG}" cmd
