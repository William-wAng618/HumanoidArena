#!/usr/bin/env bash
# Shared helpers for the HumanoidArena IsaacLab launch scripts.
#
# Every run_*.sh is a thin declarative shell over these helpers. Environment setup,
# task/YAML resolution, robot USD selection, Redis cleanup, and command execution
# live here so the scripts stay consistent with each other and with runtime_paths.sh.

if [[ -n "${_HUMANOIDARENA_LAUNCH_COMMON_SH:-}" ]]; then
  return 0
fi
readonly _HUMANOIDARENA_LAUNCH_COMMON_SH=1

# Resolve the shared environment (paths, conda env, interpreters) and pin the
# working directory to the IsaacLab project root.
init_sim_runtime() {
  local script_dir="$1"
  # shellcheck disable=SC1091
  source "${script_dir}/script/common/runtime_paths.sh"
  cd "${script_dir}" || exit 1

  PYTHON_BIN="${PYTHON_BIN:-${ISAACLAB_PYTHON}}"
  export PROJECT_ROOT="${script_dir}"
  export PYTHONPATH="${script_dir}${PYTHONPATH:+:${PYTHONPATH}}"

  # Every caller of this function launches the simulator, so fail here with the
  # interpreter named rather than deep inside Isaac Lab startup. A bare `python`
  # means the conda env was not found and PATH happened to have an unrelated one.
  require_python_module "isaaclab" "${PYTHON_BIN}"
}

require_file() {
  local label="$1"
  local path="$2"
  if [[ -z "${path}" ]]; then
    echo "Error: ${label} is empty" >&2
    exit 1
  fi
  if [[ ! -f "${path}" ]]; then
    echo "Error: ${label} not found: ${path}" >&2
    exit 1
  fi
}

require_python_module() {
  local module="$1"
  local interpreter="${2:-${PYTHON_BIN:-python}}"
  if ! "${interpreter}" -c "import ${module}" >/dev/null 2>&1; then
    echo "Error: interpreter '${interpreter}' cannot import '${module}'" >&2
    echo "Set PYTHON_BIN, GMR_PYTHON, or ISAACLAB_PYTHON to a usable environment." >&2
    exit 1
  fi
}

load_task_name_from_yaml() {
  local yaml_path="$1"
  "${PYTHON_BIN}" - "${ISAACLAB_ROOT}/tasks/common_env_config/loader.py" "${yaml_path}" <<'PY'
import importlib.util
import pathlib
import sys

loader_path = pathlib.Path(sys.argv[1])
config_path = sys.argv[2]
spec = importlib.util.spec_from_file_location("common_env_config_loader", loader_path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

task_name = module.get_env_config_task_name(config_path)
if not task_name:
    raise SystemExit(
        f"Error: env config YAML must define a top-level 'task_name': {config_path}"
    )
print(task_name)
PY
}

read_task_name_from_npz() {
  local replay_file="$1"
  "${PYTHON_BIN}" - "${replay_file}" <<'PY'
import sys

import numpy as np

with np.load(sys.argv[1], allow_pickle=True) as data:
    task = data.get("task")
    if task is None:
        raise SystemExit("Error: replay file is missing the 'task' entry")
    if hasattr(task, "item"):
        task = task.item()
    print(task)
PY
}

# Map a gym task id to its env config YAML for a backend suffix.
#
# The canonical table below covers the released tasks. Anything else falls back
# to scanning tasks/common_env_config/*_<suffix>.yaml for a unique task_name
# match, so new tasks do not need this file edited.
resolve_env_config_yaml_for_task() {
  local task_name="$1"
  local suffix="$2"

  local stem=""
  case "${task_name}" in
    Isaac-Move-Open-Door-G129-Dex3-Wholebody)                       stem="opendoor" ;;
    Isaac-Move-PickPlace-Box-G129-Dex3-Wholebody)                   stem="pickplace_box" ;;
    Isaac-Move-PickPlace-DoubleDesk-G129-Dex3-Wholebody)            stem="doubledesk" ;;
    Isaac-Move-Football-Single-G129-Dex3-Wholebody)                 stem="football_single" ;;
    Isaac-Move-Sit-Sofa-G129-Dex3-Wholebody)                        stem="livingroom_sitsofa" ;;
    Isaac-Move-Boxing-Bag-G129-Dex3-Wholebody)                      stem="boxing_bag" ;;
    Isaac-Move-SmallWarehouse-VisionNavigation-G129-Dex3-Wholebody) stem="small_warehouse_vision_navigation" ;;
  esac

  if [[ -n "${stem}" ]]; then
    local candidate="tasks/common_env_config/${stem}_${suffix}.yaml"
    if [[ -f "${ISAACLAB_ROOT}/${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  fi

  # Fallback: scan the config directory for a unique task_name match.
  "${PYTHON_BIN}" - "${ISAACLAB_ROOT}" "${task_name}" "${suffix}" <<'PY'
import importlib.util
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
target_task = sys.argv[2]
suffix = sys.argv[3]

loader_path = root / "tasks" / "common_env_config" / "loader.py"
spec = importlib.util.spec_from_file_location("common_env_config_loader", loader_path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

matches = []
for path in sorted((root / "tasks" / "common_env_config").glob(f"*_{suffix}.yaml")):
    try:
        if module.get_env_config_task_name(str(path)) == target_task:
            matches.append(str(path.relative_to(root)))
    except Exception:
        continue

if len(matches) == 1:
    print(matches[0])
    raise SystemExit(0)
if len(matches) > 1:
    print(
        f"Error: ambiguous env configs for task '{target_task}' ({suffix}): {matches}",
        file=sys.stderr,
    )
raise SystemExit(1)
PY
}

# Select the robot USD by collider mode. ROBOT_USD_OVERRIDE always wins.
setup_robot_usd_override() {
  if [[ -n "${ROBOT_USD_OVERRIDE:-}" ]]; then
    export ROBOT_USD_OVERRIDE
    return 0
  fi

  ROBOT_COLLIDER_MODE="${ROBOT_COLLIDER_MODE:-box}"
  case "${ROBOT_COLLIDER_MODE}" in
    box)
      export ROBOT_USD_OVERRIDE="${ISAACLAB_ROOT}/assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0_m2.usd"
      ;;
    fourpoints)
      export ROBOT_USD_OVERRIDE="${ISAACLAB_ROOT}/assets/robots/g1-29dof_wholebody_dex3/temp/g1_29dof_with_dex3_rev_1_0_fourpoints.usd"
      ;;
    *)
      echo "Error: ROBOT_COLLIDER_MODE must be 'box' or 'fourpoints', got: ${ROBOT_COLLIDER_MODE}" >&2
      exit 1
      ;;
  esac
}

validate_replay_mode() {
  case "$1" in
    direct|inference|direct_replay|inference_replay) return 0 ;;
    *)
      echo "Error: REPLAY_MODE must be direct|inference|direct_replay|inference_replay, got: $1" >&2
      exit 1
      ;;
  esac
}

# Clear the teleop state keys for a backend.
#
# The key sets differ per backend on purpose: twist2 carries no SMPL/GMR stream,
# and only sonic_joint29/mimic_lite publish the full GMR body set. The
# input-ready key must name the actual backend, otherwise a stale flag from a
# previous session blocks the new one.
clear_teleop_redis_keys() {
  local backend="$1"
  local redis_host="${2:-localhost}"
  local redis_port="${3:-6379}"

  if ! command -v redis-cli >/dev/null 2>&1; then
    return 0
  fi

  local -a keys=(
    action_body_unitree_g1_with_hands
    action_hand_left_unitree_g1_with_hands
    action_hand_right_unitree_g1_with_hands
    action_neck_unitree_g1_with_hands
    controller_data
    t_action
    isaac_reset_trigger
  )

  case "${backend}" in
    twist2)
      keys+=(
        isaac_input_ready_twist2_unitree_g1_with_hands
      )
      ;;
    sonic|sonic_low_latency)
      # The low-latency route publishes the plain SONIC input-ready key, so that
      # is the key that must be cleared for both.
      keys+=(
        human_smplx_data_unitree_g1_with_hands
        recording_control_unitree_g1_with_hands
        isaac_reset_complete_unitree_g1_with_hands
        isaac_input_ready_sonic_unitree_g1_with_hands
      )
      ;;
    sonic_joint29)
      keys+=(
        human_smplx_data_unitree_g1_with_hands
        human_info_unitree_g1_with_hands
        gmr_full_qpos_unitree_g1_with_hands
        gmr_joint_pos_unitree_g1_with_hands
        gmr_joint_vel_unitree_g1_with_hands
        gmr_body_pos_unitree_g1_with_hands
        gmr_body_quat_w_unitree_g1_with_hands
        gmr_frame_index_unitree_g1_with_hands
        recording_control_unitree_g1_with_hands
        isaac_reset_complete_unitree_g1_with_hands
        "isaac_input_ready_${backend}_unitree_g1_with_hands"
      )
      ;;
    mimic_lite)
      keys+=(
        human_smplx_data_unitree_g1_with_hands
        human_info_unitree_g1_with_hands
        gmr_full_qpos_unitree_g1_with_hands
        gmr_joint_pos_unitree_g1_with_hands
        gmr_joint_vel_unitree_g1_with_hands
        gmr_body_pos_unitree_g1_with_hands
        gmr_body_quat_w_unitree_g1_with_hands
        gmr_frame_index_unitree_g1_with_hands
        teleop_state_unitree_g1_with_hands
        recording_control_unitree_g1_with_hands
        isaac_reset_complete_unitree_g1_with_hands
        "isaac_input_ready_${backend}_unitree_g1_with_hands"
      )
      ;;
    *)
      echo "Error: unknown teleop backend for Redis cleanup: ${backend}" >&2
      return 1
      ;;
  esac

  redis-cli -h "${redis_host}" -p "${redis_port}" DEL "${keys[@]}" >/dev/null 2>&1 || true
}

append_image_stream_args() {
  local -n _image_target="$1"
  local transport="${IMAGE_TRANSPORT:-zmq}"

  _image_target+=(--image_transport "${transport}" --image_fps "${IMAGE_FPS:-30}")

  case "${transport}" in
    xrobot)
      _image_target+=(
        --image_xrobot_host "${IMAGE_XROBOT_HOST:-127.0.0.1}"
        --image_xrobot_port "${IMAGE_XROBOT_PORT:-12345}"
        --image_xrobot_bitrate "${IMAGE_XROBOT_BITRATE:-2097152}"
        --image_xrobot_ffmpeg "${IMAGE_XROBOT_FFMPEG:-/usr/bin/ffmpeg}"
      )
      ;;
    zmq)
      _image_target+=(--image_zmq_port "${IMAGE_ZMQ_PORT:-5555}")
      ;;
    redis)
      _image_target+=(
        --image_redis_host "${IMAGE_REDIS_HOST:-localhost}"
        --image_redis_port "${IMAGE_REDIS_PORT:-6379}"
        --image_redis_db "${IMAGE_REDIS_DB:-0}"
      )
      ;;
    dds)
      _image_target+=(--image_dds_topic "${IMAGE_DDS_TOPIC:-rt/isaac_image}")
      ;;
    *)
      echo "Error: unsupported IMAGE_TRANSPORT: ${transport}" >&2
      exit 1
      ;;
  esac
}

append_common_sim_flags() {
  local -n _flag_target="$1"

  [[ "${ENABLE_CAMERAS:-1}" == "1" ]] && _flag_target+=(--enable_cameras)
  [[ "${ENABLE_DEX3_DDS:-1}" == "1" ]] && _flag_target+=(--enable_dex3_dds)
  [[ "${HEADLESS:-0}" == "1" ]] && _flag_target+=(--headless)

  if [[ "${ENABLE_WRIST_CAMERAS:-0}" == "1" ]]; then
    _flag_target+=(
      --enable_wrist_cameras
      --left_wrist_camera_port "${LEFT_WRIST_CAMERA_PORT:-5557}"
      --right_wrist_camera_port "${RIGHT_WRIST_CAMERA_PORT:-5558}"
    )
  fi
  if [[ "${DISABLE_FRONT_CAMERA:-0}" == "1" ]]; then
    _flag_target+=(--disable_front_camera)
  fi
  if [[ -n "${VIEWPORT_CAMERA:-}" ]]; then
    _flag_target+=(--viewport_camera "${VIEWPORT_CAMERA}")
  fi
  [[ "${ENABLE_WORLD_CAMERA:-0}" == "1" ]] && _flag_target+=(--enable_world_camera)

  [[ "${REPLAY_LOOP:-0}" == "1" ]] && _flag_target+=(--replay_loop)
  [[ "${RECORD_DURING_REPLAY:-0}" == "1" ]] && _flag_target+=(--record_during_replay)
  [[ "${EXIT_WHEN_REPLAY_COMPLETE:-0}" == "1" ]] && _flag_target+=(--exit_when_replay_complete)

  if [[ -n "${EVAL_VIDEO_PATH:-}" ]]; then
    _flag_target+=(
      --video_fps "${VIDEO_FPS:-50}"
      --eval_video_camera "${EVAL_VIDEO_CAMERA:-front}"
      --eval_video_path "${EVAL_VIDEO_PATH}"
    )
  fi
}

# Run the assembled command, optionally teeing to a log file.
#
# DRY_RUN=1 prints the command instead of executing it. SAVE_LOG=0 skips the
# tee. Extra CLI arguments from the caller are appended by the script itself.
run_sim_command() {
  local log_file="$1"
  local -n _sim_cmd="$2"

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '[dry_run]'
    printf ' %q' "${_sim_cmd[@]}"
    printf '\n'
    return 0
  fi

  if [[ -n "${log_file}" && "${SAVE_LOG:-1}" == "1" ]]; then
    mkdir -p "$(dirname "${log_file}")"
    echo "[log] file=${log_file}"
    "${_sim_cmd[@]}" 2>&1 | tee -a "${log_file}"
    return "${PIPESTATUS[0]}"
  fi

  exec "${_sim_cmd[@]}"
}

# Prefer a repository-local recording directory over a personal one.
default_recording_dir() {
  printf '%s\n' "${ISAACLAB_ROOT}/recording_data/$1"
}
