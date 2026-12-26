"""Shared pure-NumPy recording, multicam vision, replay, and schema core.

This module intentionally avoids top-level imports of Isaac Sim, ``omni``,
``torch``, ``cv2``, or ``redis`` so it can be imported directly in pure-CPU
tooling and test environments.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    name: str
    scene_key: str
    rgb_field: str
    depth_field: str
    indices_key: str
    video_path_key: str
    video_fps_key: str
    video_num_frames_key: str
    depth_key: str
    raw_rgb_key: str
    video_suffix: str


CAMERA_SPECS: tuple[CameraSpec, ...] = (
    CameraSpec(
        name="front",
        scene_key="front_camera",
        rgb_field="rgb",
        depth_field="depth",
        indices_key="vision_frame_indices",
        video_path_key="vision_rgb_video_path",
        video_fps_key="vision_rgb_video_fps",
        video_num_frames_key="vision_rgb_video_num_frames",
        depth_key="vision_depth",
        raw_rgb_key="vision_rgb",
        video_suffix="front_rgb",
    ),
    CameraSpec(
        name="world",
        scene_key="world_camera",
        rgb_field="world_rgb",
        depth_field="world_depth",
        indices_key="vision_world_frame_indices",
        video_path_key="vision_world_rgb_video_path",
        video_fps_key="vision_world_rgb_video_fps",
        video_num_frames_key="vision_world_rgb_video_num_frames",
        depth_key="vision_world_depth",
        raw_rgb_key="vision_world_rgb",
        video_suffix="world_rgb",
    ),
    CameraSpec(
        name="left_wrist",
        scene_key="left_wrist_camera",
        rgb_field="left_wrist_rgb",
        depth_field="left_wrist_depth",
        indices_key="vision_left_wrist_frame_indices",
        video_path_key="vision_left_wrist_rgb_video_path",
        video_fps_key="vision_left_wrist_rgb_video_fps",
        video_num_frames_key="vision_left_wrist_rgb_video_num_frames",
        depth_key="vision_left_wrist_depth",
        raw_rgb_key="vision_left_wrist_rgb",
        video_suffix="left_wrist_rgb",
    ),
    CameraSpec(
        name="right_wrist",
        scene_key="right_wrist_camera",
        rgb_field="right_wrist_rgb",
        depth_field="right_wrist_depth",
        indices_key="vision_right_wrist_frame_indices",
        video_path_key="vision_right_wrist_rgb_video_path",
        video_fps_key="vision_right_wrist_rgb_video_fps",
        video_num_frames_key="vision_right_wrist_rgb_video_num_frames",
        depth_key="vision_right_wrist_depth",
        raw_rgb_key="vision_right_wrist_rgb",
        video_suffix="right_wrist_rgb",
    ),
)

CAMERA_SPEC_BY_NAME: dict[str, CameraSpec] = {spec.name: spec for spec in CAMERA_SPECS}

PICO_BINARY_KEYS: tuple[str, ...] = (
    "pico_left_grip_binary",
    "pico_right_grip_binary",
    "pico_left_close_trigger_binary",
    "pico_right_close_trigger_binary",
    "pico_left_open_trigger_binary",
    "pico_right_open_trigger_binary",
)

COMMON_ROBOT_KEYS: tuple[str, ...] = (
    "robot_qpos_before_decimation",
    "robot_qvel_before_decimation",
    "robot_root_position",
    "robot_root_orientation",
    "robot_root_lin_vel_local",
    "robot_root_ang_vel_local",
    "robot_root_lin_vel_world",
    "robot_root_ang_vel_world",
)

COMMON_VLA_STATE_KEYS: tuple[str, ...] = (
    "vla_state",
    "vla_state_root_rot6d",
    "vla_state_dof_pos_29",
    "vla_state_dof_vel_29",
)

COMMON_VLA_ACTION_KEYS: tuple[str, ...] = (
    "vla_action",
    "vla_action_root_xy_delta",
    "vla_action_root_z",
    "vla_action_root_rot6d",
    "vla_action_joint_pos_29",
    "vla_action_hand_binary",
    "vla_action_hand_binary_2",
)

_MULTICAM_SCHEMAS: dict[str, str] = {
    "sonic": "sonic_episode_v4_multicam",
    "twist2": "twist2_episode_v3_multicam",
    "mimic_lite": "mimic_lite_episode_v2_multicam",
}


# ---------------------------------------------------------------------------
# Reward tracking
# ---------------------------------------------------------------------------


def reward_scalar(env: Any) -> float:
    """Safely extract the scalar step reward from an Isaac Lab environment."""
    try:
        from tools.get_reward import get_step_reward_value

        reward = get_step_reward_value(env)
        if hasattr(reward, "numel") and hasattr(reward, "detach"):
            if int(reward.numel()) == 0:
                return 0.0
            return float(reward.detach().reshape(-1)[0].item())
        return float(reward)
    except Exception:
        return 0.0


def reward_success_flag(reward: float, tol: float = 1e-6) -> bool:
    """Return True when a scalar reward exceeds the success tolerance."""
    try:
        return float(reward) > float(tol)
    except Exception:
        return False


class ReplayRewardTracker:
    """Tracks final/max reward and any-success flags across a replay episode."""

    def __init__(self, *, tol: float = 1e-6) -> None:
        self.tol = float(tol)
        self.final_reward: float | None = None
        self.max_reward: float | None = None
        self.any_success: bool = False

    def reset(self) -> None:
        self.final_reward = None
        self.max_reward = None
        self.any_success = False

    def update(self, env: Any) -> float:
        reward = reward_scalar(env)
        self.final_reward = reward
        if self.max_reward is None:
            self.max_reward = reward
        else:
            self.max_reward = max(self.max_reward, reward)
        if reward_success_flag(reward, tol=self.tol):
            self.any_success = True
        return reward

    def finalize_into_buffer(
        self,
        env: Any,
        recording_buffer: list[dict[str, Any]] | None,
        *,
        provider_label: str,
    ) -> dict[str, Any]:
        final_reward = self.update(env)
        max_reward = final_reward if self.max_reward is None else self.max_reward
        any_success = bool(self.any_success or reward_success_flag(max_reward, tol=self.tol))
        if recording_buffer:
            last_frame = recording_buffer[-1]
            last_frame["rerecord_final_reward"] = final_reward
            last_frame["rerecord_max_reward"] = max_reward
            last_frame["rerecord_any_success"] = any_success
        print(f"[{provider_label}] Final rerecord reward={final_reward:.4f}")
        print(
            f"[{provider_label}] Max rerecord reward={max_reward:.4f} "
            f"any_success={str(any_success).lower()}"
        )
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rerecord_final_reward": self.final_reward,
            "rerecord_max_reward": self.max_reward,
            "rerecord_any_success": self.any_success,
        }


# ---------------------------------------------------------------------------
# Multicam vision capture and MP4/depth serialization
# ---------------------------------------------------------------------------


def collect_multicam_vision_state(
    env: Any,
    *,
    camera_names: Sequence[str] = ("front", "world", "left_wrist", "right_wrist"),
    include_world: bool = True,
) -> dict[str, Any]:
    """Capture RGB and depth arrays from configured Isaac Lab scene cameras."""
    vision: dict[str, Any] = {
        "rgb": None,
        "depth": None,
        "world_rgb": None,
        "world_depth": None,
        "left_wrist_rgb": None,
        "left_wrist_depth": None,
        "right_wrist_rgb": None,
        "right_wrist_depth": None,
    }
    try:
        scene = env.scene
        scene_keys = set(scene.keys())
        for cam_name in camera_names:
            if cam_name == "world" and not include_world:
                continue
            spec = CAMERA_SPEC_BY_NAME[cam_name]
            if spec.scene_key not in scene_keys:
                continue
            camera = scene[spec.scene_key]
            outputs = camera.data.output
            if "rgb" in outputs:
                vision[spec.rgb_field] = outputs["rgb"][0].cpu().numpy().copy()
            if "distance_to_image_plane" in outputs:
                vision[spec.depth_field] = outputs["distance_to_image_plane"][0].cpu().numpy().copy()
    except Exception:
        return vision
    return vision


def _default_video_writer(frames: list[np.ndarray], output_path: str, *, fps: float) -> int:
    from action_provider.vision_video import write_rgb_video_mp4

    return int(write_rgb_video_mp4(frames, output_path, fps=fps))


def store_camera_streams(
    organized: dict[str, Any],
    data_buffer: Sequence[Mapping[str, Any]],
    *,
    vision_getter: Callable[[Mapping[str, Any]], Mapping[str, Any] | None],
    timestamp_us: int,
    save_dir: str | None,
    task_name: str,
    fps: float,
    camera_names: Sequence[str] = ("front", "world", "left_wrist", "right_wrist"),
    video_writer: Callable[..., int] | None = None,
    multicam_schema: str | None = None,
) -> bool:
    """Serialize captured camera streams as MP4 videos (or raw uint8 arrays) + float16 depth.

    Preserves the exact NPZ key layout used by downstream LeRobot converters:
    ``vision_storage_format="video_v1"``, ``vision_rgb_video_path`` for front,
    and ``vision_{cam}_rgb_video_path`` for auxiliary cameras.

    Returns True when any non-front camera stream was written.
    """
    writer = video_writer if video_writer is not None else _default_video_writer
    rgb_streams: dict[str, list[np.ndarray]] = {name: [] for name in camera_names}
    depth_streams: dict[str, list[np.ndarray]] = {name: [] for name in camera_names}
    index_streams: dict[str, list[int]] = {name: [] for name in camera_names}

    for idx, frame in enumerate(data_buffer):
        vision = vision_getter(frame)
        if not isinstance(vision, Mapping):
            continue
        for cam_name in camera_names:
            spec = CAMERA_SPEC_BY_NAME[cam_name]
            rgb = vision.get(spec.rgb_field)
            depth = vision.get(spec.depth_field)
            if rgb is not None:
                rgb_streams[cam_name].append(rgb)
                index_streams[cam_name].append(idx)
            if depth is not None:
                depth_streams[cam_name].append(depth)

    if not any(rgb_streams[name] for name in camera_names):
        return False

    organized["vision_storage_format"] = np.array("video_v1")
    wrote_non_front = False

    for cam_name in camera_names:
        frames = rgb_streams[cam_name]
        if not frames:
            continue
        spec = CAMERA_SPEC_BY_NAME[cam_name]
        organized[spec.indices_key] = np.array(index_streams[cam_name], dtype=np.int32)
        organized[spec.video_fps_key] = np.array(fps, dtype=np.float32)
        if save_dir:
            basename = f"{task_name}_{timestamp_us}_{spec.video_suffix}.mp4"
            video_relpath = os.path.join("videos", basename)
            video_abspath = os.path.join(save_dir, video_relpath)
            written = writer(frames, video_abspath, fps=fps)
            organized[spec.video_path_key] = np.array(video_relpath)
            organized[spec.video_num_frames_key] = np.array(written, dtype=np.int32)
        else:
            organized[spec.raw_rgb_key] = np.array(frames, dtype=np.uint8)
        depths = depth_streams[cam_name]
        if depths:
            organized[spec.depth_key] = np.asarray(depths, dtype=np.float16)
        if cam_name != "front":
            wrote_non_front = True

    if wrote_non_front and multicam_schema:
        organized["schema_version"] = np.array(multicam_schema)
    return wrote_non_front


# ---------------------------------------------------------------------------
# Replay helpers & declarative source passthrough
# ---------------------------------------------------------------------------


def load_replay_array(
    replay_data: Mapping[str, Any],
    *keys: str,
    required: bool = False,
    error_prefix: str = "[replay]",
) -> np.ndarray | None:
    """Return a copy of the first matching key from an NPZ-like mapping."""
    for key in keys:
        if key in replay_data:
            return np.asarray(replay_data[key]).copy()
    if required:
        raise KeyError(f"{error_prefix} replay npz missing keys: {keys}")
    return None


def load_replay_object_states(
    replay_data: Any,
    *,
    prefix: str,
    suffixes: Mapping[str, str],
) -> dict[str, dict[str, np.ndarray]]:
    """Load ``env_obj_*`` or ``episode_init_env_obj_*`` arrays grouped by object name."""
    states: dict[str, dict[str, np.ndarray]] = {}
    files = replay_data.files if hasattr(replay_data, "files") else list(replay_data.keys())
    for key in files:
        if not key.startswith(prefix):
            continue
        for suffix, field_name in suffixes.items():
            if key.endswith(suffix):
                object_name = key[len(prefix) : -len(suffix)]
                states.setdefault(object_name, {})[field_name] = np.asarray(
                    replay_data[key]
                ).copy()
                break
    return states


def get_current_replay_object_state(
    env: Any,
    object_name: str,
    *,
    include_orientation: bool = False,
) -> dict[str, np.ndarray] | None:
    """Read current world root state for a named replay object from ``env.scene``."""
    try:
        from common_env_objects import resolve_env_object_scene_key

        scene_key = resolve_env_object_scene_key(env, env.cfg, object_name)
        if scene_key is None:
            return None
        obj = env.scene[scene_key]
        root_state = obj.data.root_state_w
        state = {
            "position": root_state[0, 0:3].detach().cpu().numpy().astype(np.float32),
            "linear_velocity": root_state[0, 7:10].detach().cpu().numpy().astype(np.float32),
            "angular_velocity": root_state[0, 10:13].detach().cpu().numpy().astype(np.float32),
        }
        if include_orientation:
            state["orientation"] = root_state[0, 3:7].detach().cpu().numpy().astype(np.float32)
        return state
    except Exception:
        return None


def log_replay_joint_position_error(
    current_pos: np.ndarray,
    replay_pos: np.ndarray | None,
    frame_idx: int,
    *,
    mae_sum: float,
    mae_count: int,
    provider_label: str,
    log_every: int = 50,
    prefix: str = "Replay joint err",
) -> tuple[float, int]:
    """Accumulate and periodically log replay joint MAE/max error.

    Preserves the exact stdout format parsed by downstream replay validators.
    """
    if replay_pos is None or len(replay_pos) == 0:
        return mae_sum, mae_count
    compare_idx = min(frame_idx + 1, len(replay_pos) - 1)
    recorded = np.asarray(replay_pos[compare_idx], dtype=np.float32).reshape(-1)
    current = np.asarray(current_pos, dtype=np.float32).reshape(-1)
    dims = min(current.shape[0], recorded.shape[0])
    if dims <= 0:
        return mae_sum, mae_count
    err = np.abs(current[:dims] - recorded[:dims])
    mae = float(err.mean())
    max_err = float(err.max())
    mae_sum += mae
    mae_count += 1
    running_mae = mae_sum / max(1, mae_count)
    if frame_idx < 3 or frame_idx % log_every == 0:
        print(
            f"[{provider_label}] {prefix}: frame={frame_idx} "
            f"compare_to_recorded_frame={compare_idx} "
            f"mae={mae:.6f} rad max={max_err:.6f} rad "
            f"running_mae={running_mae:.6f} rad"
        )
    return mae_sum, mae_count


def log_replay_initial_object_state_error(
    env: Any,
    replay_init_objects: Mapping[str, Mapping[str, np.ndarray]],
    *,
    provider_label: str,
) -> None:
    """Log initial object pose/velocity error against ``episode_init_env_obj_*``."""
    if not replay_init_objects:
        return
    field_units = {"position": "m", "linear_velocity": "m/s", "angular_velocity": "rad/s"}
    field_labels = {"position": "init_pos", "linear_velocity": "init_lin_vel", "angular_velocity": "init_ang_vel"}
    for object_name, recorded_fields in replay_init_objects.items():
        current_state = get_current_replay_object_state(env, object_name, include_orientation=True)
        if current_state is None:
            continue
        parts = []
        for field_name in ("position", "linear_velocity", "angular_velocity"):
            recorded = recorded_fields.get(field_name)
            if recorded is None:
                continue
            recorded_arr = np.asarray(recorded, dtype=np.float32).reshape(-1)
            current_arr = np.asarray(current_state[field_name], dtype=np.float32).reshape(-1)
            dims = min(current_arr.shape[0], recorded_arr.shape[0])
            if dims <= 0:
                continue
            err = np.abs(current_arr[:dims] - recorded_arr[:dims])
            parts.append(
                f"{field_labels[field_name]}_mae={float(err.mean()):.6f} {field_units[field_name]} "
                f"max={float(err.max()):.6f} {field_units[field_name]}"
            )
        if parts:
            print(f"[{provider_label}] Replay env init err: object={object_name} " + " ".join(parts))


def log_replay_object_state_error(
    env: Any,
    replay_objects: Mapping[str, Mapping[str, np.ndarray]],
    frame_idx: int,
    *,
    err_sums: dict[tuple[str, str], float],
    err_counts: dict[tuple[str, str], int],
    provider_label: str,
    log_every: int = 50,
) -> None:
    """Periodically log per-object replay error against recorded ``env_obj_*`` series."""
    if not replay_objects or not (frame_idx < 3 or frame_idx % log_every == 0):
        return
    field_units = {"position": "m", "linear_velocity": "m/s", "angular_velocity": "rad/s"}
    field_labels = {"position": "pos", "linear_velocity": "lin_vel", "angular_velocity": "ang_vel"}
    for object_name, recorded_fields in replay_objects.items():
        current_state = get_current_replay_object_state(env, object_name)
        if current_state is None:
            continue
        parts = []
        object_compare_idx = None
        for field_name in ("position", "linear_velocity", "angular_velocity"):
            recorded_series = recorded_fields.get(field_name)
            if recorded_series is None or len(recorded_series) == 0:
                continue
            compare_idx = min(frame_idx + 1, len(recorded_series) - 1)
            object_compare_idx = compare_idx
            recorded = np.asarray(recorded_series[compare_idx], dtype=np.float32).reshape(-1)
            current = np.asarray(current_state[field_name], dtype=np.float32).reshape(-1)
            dims = min(current.shape[0], recorded.shape[0])
            if dims <= 0:
                continue
            err = np.abs(current[:dims] - recorded[:dims])
            mae = float(err.mean())
            max_err = float(err.max())
            stat_key = (object_name, field_name)
            err_sums[stat_key] = err_sums.get(stat_key, 0.0) + mae
            err_counts[stat_key] = err_counts.get(stat_key, 0) + 1
            running_mae = err_sums[stat_key] / err_counts[stat_key]
            unit = field_units[field_name]
            parts.append(
                f"{field_labels[field_name]}_mae={mae:.6f} {unit} "
                f"max={max_err:.6f} {unit} running={running_mae:.6f} {unit}"
            )
        if parts:
            print(
                f"[{provider_label}] Replay env err: frame={frame_idx} "
                f"compare_to_recorded_frame={object_compare_idx if object_compare_idx is not None else frame_idx} "
                f"object={object_name} "
                + " ".join(parts)
            )


class SourceFieldPassthrough:
    """Declarative registry of source-NPZ arrays preserved verbatim during direct_replay.

    Any field registered here that exists in the source NPZ is loaded once and
    made available per frame, preventing silent zero-fill regressions when new
    model-IO, timing, or telemetry fields are added to a backend.
    """

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray] | None = None,
        *,
        aliases: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self._arrays: dict[str, np.ndarray] = dict(arrays or {})
        self._aliases: dict[str, tuple[str, ...]] = dict(aliases or {})

    @classmethod
    def from_npz(
        cls,
        replay_data: Mapping[str, Any],
        keys: Sequence[str],
        *,
        aliases: Mapping[str, tuple[str, ...]] | None = None,
    ) -> "SourceFieldPassthrough":
        loaded: dict[str, np.ndarray] = {}
        alias_map = dict(aliases or {})
        for key in keys:
            candidates = (key,) + tuple(alias_map.get(key, ()))
            for candidate in candidates:
                if candidate in replay_data:
                    loaded[key] = np.asarray(replay_data[candidate]).copy()
                    break
        return cls(loaded, aliases=alias_map)

    def has(self, key: str) -> bool:
        return key in self._arrays

    def get_array(self, key: str) -> np.ndarray | None:
        return self._arrays.get(key)

    def present_keys(self) -> tuple[str, ...]:
        return tuple(self._arrays.keys())

    def get_frame_value(self, key: str, frame_idx: int) -> np.ndarray | None:
        arr = self._arrays.get(key)
        if arr is None or arr.ndim == 0 or frame_idx < 0 or frame_idx >= arr.shape[0]:
            return None
        return np.asarray(arr[frame_idx]).copy()

    def slice_frame(self, frame_idx: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for key, arr in self._arrays.items():
            if arr.ndim > 0 and 0 <= frame_idx < arr.shape[0]:
                out[key] = np.asarray(arr[frame_idx]).copy()
        return out


# ---------------------------------------------------------------------------
# Common episode assembly & schema contract validation
# ---------------------------------------------------------------------------


def stack_frame_path(
    data_buffer: Sequence[Mapping[str, Any]],
    path: tuple[str, ...],
    dtype: Any = None,
) -> np.ndarray:
    """Stack values retrieved along a nested dict path from every frame."""
    values = []
    for frame in data_buffer:
        current: Any = frame
        for key in path:
            current = current[key]
        values.append(np.asarray(current))
    stacked = np.stack(values)
    return stacked.astype(dtype) if dtype is not None else stacked


def extract_controller_binary_column(
    data_buffer: Sequence[Mapping[str, Any]],
    name: str,
    *,
    section: str = "human_raw",
) -> np.ndarray:
    """Extract a boolean Pico controller binary column from recorded frames."""
    vals = []
    for frame in data_buffer:
        cb = frame.get(section, {}).get("controller_binary")
        vals.append(bool(cb.get(name, False)) if isinstance(cb, Mapping) else False)
    return np.asarray(vals, dtype=np.bool_)


def populate_common_episode_fields(
    organized: dict[str, Any],
    data_buffer: Sequence[Mapping[str, Any]],
    *,
    seed: Any = None,
    seed_source: Any = None,
    extra_metadata: Mapping[str, Any] | None = None,
    include_pico_binary: bool = False,
    pico_section: str = "human_raw",
) -> dict[str, Any]:
    """Attach seed, rerecord reward metrics, optional metadata JSON, and Pico flags."""
    if seed is not None:
        try:
            seed_int = int(seed)
        except (TypeError, ValueError):
            seed_int = -1
        if seed_int >= 0:
            organized["episode_object_seed"] = np.array(seed_int, dtype=np.int64)
            if seed_source:
                organized["episode_object_seed_source"] = np.array(str(seed_source))

    if data_buffer:
        last_frame = data_buffer[-1]
        final_reward = last_frame.get("rerecord_final_reward")
        if final_reward is not None:
            organized["rerecord_final_reward"] = np.array(float(final_reward), dtype=np.float32)
        max_reward = last_frame.get("rerecord_max_reward")
        if max_reward is not None:
            organized["rerecord_max_reward"] = np.array(float(max_reward), dtype=np.float32)
        any_success = last_frame.get("rerecord_any_success")
        if any_success is not None:
            organized["rerecord_any_success"] = np.array(bool(any_success), dtype=np.bool_)

    if include_pico_binary:
        for key in PICO_BINARY_KEYS:
            short_name = key[len("pico_") :]
            organized[key] = extract_controller_binary_column(
                data_buffer, short_name, section=pico_section
            )

    if extra_metadata:
        organized["metadata"] = np.array(json.dumps(dict(extra_metadata), ensure_ascii=False))
    return organized


def _scalar_item(value: Any) -> Any:
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0].item()
    return arr


def validate_episode_dict(
    organized: Mapping[str, Any],
    *,
    backend: str,
    source_npz: Mapping[str, Any] | None = None,
    passthrough_keys: Sequence[str] = (),
    require_vla: bool = True,
    require_pico_binary: bool = True,
) -> list[str]:
    """Validate an organized episode dictionary against the common schema contract.

    Returns a list of human-readable error strings (empty list means valid).
    When ``source_npz`` and ``passthrough_keys`` are provided, also verifies that
    no numeric source array that was non-zero silently collapsed to all zeros.
    """
    errors: list[str] = []

    if "schema_version" not in organized:
        errors.append("missing schema_version")
    if "num_frames" not in organized:
        errors.append("missing num_frames")
        return errors

    num_frames = int(_scalar_item(organized["num_frames"]))
    if num_frames <= 0:
        errors.append(f"invalid num_frames={num_frames}")
        return errors

    if "episode_object_seed" in organized:
        seed_val = int(_scalar_item(organized["episode_object_seed"]))
        if seed_val < 0:
            errors.append(f"invalid episode_object_seed={seed_val} (must be >= 0 or omitted)")

    for key in COMMON_ROBOT_KEYS:
        if key not in organized:
            errors.append(f"missing common robot key: {key}")
        else:
            arr = np.asarray(organized[key])
            if arr.ndim == 0 or arr.shape[0] != num_frames:
                errors.append(f"{key} leading dim {arr.shape} != num_frames={num_frames}")

    if require_pico_binary:
        for key in PICO_BINARY_KEYS:
            if key not in organized:
                errors.append(f"missing pico binary key: {key}")
            else:
                arr = np.asarray(organized[key])
                if arr.ndim != 1 or arr.shape[0] != num_frames:
                    errors.append(f"{key} shape {arr.shape} != ({num_frames},)")

    if require_vla:
        for key in COMMON_VLA_STATE_KEYS + COMMON_VLA_ACTION_KEYS:
            if key not in organized:
                errors.append(f"missing vla key: {key}")
            else:
                arr = np.asarray(organized[key])
                if arr.ndim == 0 or arr.shape[0] != num_frames:
                    errors.append(f"{key} leading dim {arr.shape} != num_frames={num_frames}")
        if "vla_state" in organized and np.asarray(organized["vla_state"]).shape != (num_frames, 64):
            errors.append(
                f"vla_state shape {np.asarray(organized['vla_state']).shape} != ({num_frames}, 64)"
            )
        if "vla_action" in organized and np.asarray(organized["vla_action"]).shape != (num_frames, 40):
            errors.append(
                f"vla_action shape {np.asarray(organized['vla_action']).shape} != ({num_frames}, 40)"
            )

    if source_npz is not None:
        for key in passthrough_keys:
            if key not in source_npz:
                continue
            if key not in organized:
                errors.append(f"[{backend}] passthrough key missing in output: {key}")
                continue
            src = np.asarray(source_npz[key])
            dst = np.asarray(organized[key])
            if np.issubdtype(src.dtype, np.number) and np.issubdtype(dst.dtype, np.number):
                if np.any(src != 0) and not np.any(dst != 0):
                    errors.append(f"[{backend}] passthrough key collapsed to all-zero: {key}")
                if np.issubdtype(src.dtype, np.integer) and src.size > 0 and dst.size > 0:
                    if not np.all(src == -1) and np.all(dst == -1):
                        errors.append(f"[{backend}] passthrough key collapsed to all -1: {key}")

    return errors
