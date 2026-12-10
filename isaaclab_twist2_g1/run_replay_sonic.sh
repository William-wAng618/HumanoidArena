#!/usr/bin/env bash
# Replay a recorded SONIC episode in the local simulator.
#
#   REPLAY_FILE=/path/to/episode.npz bash run_replay_sonic.sh [sim_main args...]
#
# The task id and env config are inferred from the npz when not given.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/script/common/launch_common.sh"
init_sim_runtime "${SCRIPT_DIR}"

REPLAY_FILE="${REPLAY_FILE:-}"
REPLAY_MODE="${REPLAY_MODE:-direct_replay}"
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

SONIC_ENCODER_PATH="${SONIC_ENCODER_PATH:-${SONIC_POLICY_ROOT}/model_encoder.onnx}"
SONIC_DECODER_PATH="${SONIC_DECODER_PATH:-${SONIC_POLICY_ROOT}/model_decoder.onnx}"

IMAGE_TRANSPORT="${IMAGE_TRANSPORT:-zmq}"
IMAGE_FPS="${IMAGE_FPS:-30}"
LEFT_WRIST_CAMERA_PORT="${LEFT_WRIST_CAMERA_PORT:-5557}"
RIGHT_WRIST_CAMERA_PORT="${RIGHT_WRIST_CAMERA_PORT:-5558}"
SEED="${SEED:-42}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs/sonic_replay}"
SIM_LOG="${SIM_LOG:-${LOG_DIR}/sim_main_$(date +%Y%m%d_%H%M%S).log}"

if [[ -z "${REPLAY_FILE}" ]]; then
  echo "Usage: REPLAY_FILE=/path/to/episode.npz bash $0 [sim_main args...]" >&2
  exit 1
fi
require_file "replay file" "${REPLAY_FILE}"
validate_replay_mode "${REPLAY_MODE}"
require_file "SONIC encoder" "${SONIC_ENCODER_PATH}"
require_file "SONIC decoder" "${SONIC_DECODER_PATH}"
require_python_module "onnxruntime"

REPLAY_FILE="$(realpath "${REPLAY_FILE}")"
TASK_NAME="${TASK_NAME:-$(read_task_name_from_npz "${REPLAY_FILE}")}"
if [[ -z "${ENV_CONFIG_YAML}" ]]; then
  if ! ENV_CONFIG_YAML="$(resolve_env_config_yaml_for_task "${TASK_NAME}" "sonic")"; then
    echo "Error: cannot infer the SONIC env config for task '${TASK_NAME}'. Set ENV_CONFIG_YAML explicitly." >&2
    exit 1
  fi
fi
setup_robot_usd_override
# A crashed teleop session can leave recording_control or a stale input-ready flag
# behind; replay would then start an unwanted episode recording.
clear_teleop_redis_keys "sonic" "${SONIC_REDIS_HOST:-localhost}" "${SONIC_REDIS_PORT:-6379}"

echo "[sonic replay] file=${REPLAY_FILE} mode=${REPLAY_MODE} loop=${REPLAY_LOOP}"
echo "[sonic replay] task=${TASK_NAME} env_config=${ENV_CONFIG_YAML} seed=${SEED}"
echo "[sonic replay] robot_usd=${ROBOT_USD_OVERRIDE} (mode=${ROBOT_COLLIDER_MODE})"
echo "[sonic replay] python=${PYTHON_BIN}"
echo "[sonic replay] log=${SIM_LOG}"

cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/sim_main.py"
  --device "${RUN_DEVICE}"
  --env_config_yaml "${ENV_CONFIG_YAML}"
  --task "${TASK_NAME}"
  --robot_type "${ROBOT_TYPE}"
  --input_source replay
  --gmt_backend sonic
  --sonic_encoder_path "${SONIC_ENCODER_PATH}"
  --sonic_decoder_path "${SONIC_DECODER_PATH}"
  --replay_file "${REPLAY_FILE}"
  --replay_mode "${REPLAY_MODE}"
  --seed "${SEED}"
)
append_image_stream_args cmd
append_common_sim_flags cmd
(( $# > 0 )) && cmd+=("$@")

run_sim_command "${SIM_LOG}" cmd
