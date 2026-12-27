"""Streaming, atomic subset converter for HumanoidArena refpose_v3_1 LeRobot datasets."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .specs import (
    ACTION_DIM,
    CAMERA_SPECS,
    DEFAULT_FPS,
    PROTOCOL_ROBOT_TYPE,
    STATE_DIM,
    CameraSpec,
)

GRIPPER_NORMALIZED_STATS: dict[str, float] = {
    "min": 0.0,
    "max": 1.0,
    "mean": 0.5,
    "std": 0.5,
    "q01": 0.0,
    "q99": 1.0,
}


def _scalar(value: Any) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0].item()
    raise ValueError(f"Expected a scalar value, got shape {arr.shape}")


def _text(value: Any) -> str:
    value = _scalar(value)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def infer_num_frames(data: Any) -> int:
    if "num_frames" in data:
        return int(_scalar(data["num_frames"]))
    return int(np.asarray(data["robot_qpos_before_decimation"]).shape[0])


def infer_fps(common: Any, backend: str, npz_paths: list[Path], fps_override: int | None) -> int:
    if fps_override is not None:
        return int(fps_override)
    try:
        if backend == "twist2":
            return common.infer_twist2_fps(npz_paths, None)
        return common.infer_sonic_fps(npz_paths, None)
    except ValueError:
        return DEFAULT_FPS


def build_dataset_features(
    image_shape: tuple[int, int, int],
    cameras: Iterable[str],
    *,
    use_videos: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build LeRobot feature definitions using tuple shapes required by validate_frame()."""
    import smpl_lerobot_v3_common as common

    cam_tuple = tuple(cameras)
    if not cam_tuple:
        raise ValueError("At least one camera is required")
    if len(common.STATE_NAMES) != STATE_DIM or len(common.ACTION_NAMES) != ACTION_DIM:
        raise AssertionError(
            f"Unexpected refpose_v3_1 dimensions: state={len(common.STATE_NAMES)}, action={len(common.ACTION_NAMES)}"
        )

    dtype = "video" if use_videos else "image"
    shape_tuple = tuple(int(v) for v in image_shape)
    if len(shape_tuple) != 3:
        raise ValueError(f"Expected 3D HWC image shape, got {image_shape}")

    features: dict[str, dict[str, Any]] = {}
    for cam in cam_tuple:
        spec = CAMERA_SPECS[cam]
        features[spec.feature_key] = {
            "dtype": dtype,
            "shape": shape_tuple,
            "names": ["height", "width", "channels"],
        }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": (len(common.STATE_NAMES),),
        "names": list(common.STATE_NAMES),
    }
    features["action"] = {
        "dtype": "float32",
        "shape": (len(common.ACTION_NAMES),),
        "names": list(common.ACTION_NAMES),
    }
    return features


def probe_video_shape(video_path: Path) -> tuple[int, int, int]:
    """Read the first frame of a video file and return its (H, W, 3) shape."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise ValueError(f"Video has no decodable first frame: {video_path}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected BGR HWC 3-channel video, got {frame.shape}: {video_path}")
    return int(frame.shape[0]), int(frame.shape[1]), 3


def _resolve_camera_video_path(npz_path: Path, data: Any, camera: CameraSpec) -> Path:
    raw = _text(data[camera.path_key])
    path = Path(raw)
    if not path.is_absolute():
        path = npz_path.parent / path
    if not path.is_file():
        raise FileNotFoundError(f"{npz_path}: missing {camera.name} video {path}")
    return path


def validate_camera(
    npz_path: Path,
    data: Any,
    camera: CameraSpec,
    num_frames: int,
    *,
    expected_fps: int | None = None,
    strict_indices: bool = True,
) -> Path | None:
    """Validate one camera's metadata and return its video path (None if embedded vision_rgb)."""
    if camera.path_key not in data:
        if camera.name == "front" and "vision_rgb" in data:
            rgb = np.asarray(data["vision_rgb"])
            if rgb.ndim != 4 or rgb.shape[3] != 3:
                raise ValueError(f"{npz_path}: unexpected vision_rgb shape {rgb.shape}")
            if strict_indices and rgb.shape[0] != num_frames:
                raise ValueError(
                    f"{npz_path}: vision_rgb has {rgb.shape[0]} frames, expected {num_frames}"
                )
            return None
        raise KeyError(f"{npz_path}: missing {camera.path_key}")

    if camera.count_key in data:
        n_video = int(_scalar(data[camera.count_key]))
        if strict_indices and n_video != num_frames:
            raise ValueError(f"{npz_path}: {camera.count_key}={n_video} != num_frames={num_frames}")

    if expected_fps is not None and camera.fps_key in data:
        fps = float(_scalar(data[camera.fps_key]))
        if abs(fps - expected_fps) > 1e-3:
            raise ValueError(f"{npz_path}: {camera.fps_key}={fps}, expected {expected_fps}")

    if camera.frame_index_key in data:
        indices = np.asarray(data[camera.frame_index_key], dtype=np.int64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= num_frames):
            raise ValueError(
                f"{npz_path}: {camera.frame_index_key} out of range for {num_frames} frames"
            )
        if strict_indices and not np.array_equal(indices, np.arange(num_frames, dtype=np.int64)):
            raise ValueError(
                f"{npz_path}: {camera.frame_index_key} is not exactly 0..{num_frames - 1}"
            )
    elif strict_indices:
        raise KeyError(f"{npz_path}: missing {camera.frame_index_key}")

    return _resolve_camera_video_path(npz_path, data, camera)


def build_episode_state_action(
    backend: str,
    data: Any,
    *,
    num_frames: int,
    fps: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute canonical refpose_v3_1 (state[N,64], action[N,40], valid_controller_frames)."""
    import smpl_lerobot_v3_common as common

    qpos = np.asarray(data["robot_qpos_before_decimation"], dtype=np.float32)
    qvel = np.asarray(data["robot_qvel_before_decimation"], dtype=np.float32)
    root_orientation = np.asarray(data["robot_root_orientation"], dtype=np.float32)

    if qpos.ndim != 2 or qpos.shape != (num_frames, 29):
        raise ValueError(f"robot_qpos_before_decimation shape {qpos.shape}, expected ({num_frames}, 29)")
    if qvel.shape != qpos.shape:
        raise ValueError(f"robot_qvel_before_decimation shape {qvel.shape}, expected {qpos.shape}")
    if root_orientation.shape != (num_frames, 4):
        raise ValueError(f"robot_root_orientation shape {root_orientation.shape}, expected ({num_frames}, 4)")

    if backend == "twist2":
        qpos = common.reorder_twist2_to_canonical_29(qpos)
        qvel = common.reorder_twist2_to_canonical_29(qvel)

    state = common.extract_canonical_state_v3(
        root_orientation=root_orientation,
        joint_pos=qpos,
        joint_vel=qvel,
    )

    valid_ctrl = num_frames
    if backend == "sonic":
        action = common.build_sonic_rotlocal_v3_actions(
            data,
            num_frames=num_frames,
            robot_root_orientation=root_orientation,
        )
    elif backend == "twist2":
        control_dt = common.infer_twist2_control_dt(data, fps)
        action = common.build_twist2_rotlocal_v3_actions(
            data,
            num_frames=num_frames,
            control_dt=control_dt,
            robot_root_orientation=root_orientation,
        )
    elif backend == "mimic_lite":
        left_hand, right_hand, valid_ctrl = common.decode_mimic_hand_binary(data, num_frames)
        action = common.build_sonic_rotlocal_v3_actions(
            common.MimicAsSonicView(data, left_hand, right_hand),
            num_frames=num_frames,
            robot_root_orientation=root_orientation,
        )
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    if state.shape != (num_frames, STATE_DIM):
        raise ValueError(f"state shape {state.shape}, expected ({num_frames}, {STATE_DIM})")
    if action.shape != (num_frames, ACTION_DIM):
        raise ValueError(f"action shape {action.shape}, expected ({num_frames}, {ACTION_DIM})")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Non-finite value detected in state or action")

    return state, action, valid_ctrl


def patch_gripper_action_stats(dataset_root: Path) -> None:
    """Normalize action.hand_binary.{left,right} stats in meta/stats.json in-place.

    Writes no backup files into the dataset directory so releases stay clean.
    """
    info_path = dataset_root / "meta" / "info.json"
    stats_path = dataset_root / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)

    info = _load_json(info_path)
    names = info["features"]["action"]["names"]
    left_idx = names.index("action.hand_binary.left")
    right_idx = names.index("action.hand_binary.right")

    stats = _load_json(stats_path)
    action_stats = stats["action"]
    for idx in (left_idx, right_idx):
        for key, value in GRIPPER_NORMALIZED_STATS.items():
            if key not in action_stats or len(action_stats[key]) <= idx:
                raise ValueError(f"Malformed meta/stats.json entry: action.{key}")
            action_stats[key][idx] = value

    stats_path.write_text(json.dumps(stats, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_dataset(
    dataset_root: Path,
    *,
    cameras: Iterable[str],
    backend: str,
    instruction: str,
    expected_episodes: int,
    expected_frames: int,
    fps: int,
) -> dict[str, int]:
    """Read-only structural validation of a finalized LeRobot subset."""
    import pandas as pd

    info = _load_json(dataset_root / "meta" / "info.json")
    problems: list[str] = []

    if int(info.get("total_episodes", -1)) != expected_episodes:
        problems.append(f"total_episodes={info.get('total_episodes')} != {expected_episodes}")
    if int(info.get("total_frames", -1)) != expected_frames:
        problems.append(f"total_frames={info.get('total_frames')} != {expected_frames}")
    if int(info.get("total_tasks", -1)) != 1:
        problems.append(f"total_tasks={info.get('total_tasks')} != 1")
    if int(info.get("fps", -1)) != fps:
        problems.append(f"fps={info.get('fps')} != {fps}")
    if str(info.get("robot_type")) != PROTOCOL_ROBOT_TYPE:
        problems.append(f"robot_type={info.get('robot_type')} != {PROTOCOL_ROBOT_TYPE}")

    features = info.get("features", {})
    for cam in cameras:
        key = CAMERA_SPECS[cam].feature_key
        if key not in features:
            problems.append(f"missing feature {key}")
    if features.get("observation.state", {}).get("shape") != [STATE_DIM]:
        problems.append("observation.state shape mismatch")
    if features.get("action", {}).get("shape") != [ACTION_DIM]:
        problems.append("action shape mismatch")

    protocol = info.get("vla_protocol", {})
    if protocol.get("schema") != "unitree_g1_gmt_refpose_v3_1":
        problems.append(f"unexpected vla_protocol.schema={protocol.get('schema')!r}")
    if protocol.get("backend_source") != backend:
        problems.append(f"unexpected vla_protocol.backend_source={protocol.get('backend_source')!r}")

    tasks_df = pd.read_parquet(dataset_root / "meta" / "tasks.parquet")
    if tasks_df.index.tolist() != [instruction]:
        problems.append(f"task string mismatch: {tasks_df.index.tolist()!r} != {[instruction]!r}")
    if tasks_df["task_index"].tolist() != [0]:
        problems.append(f"task_index mismatch: {tasks_df['task_index'].tolist()!r}")

    ep_files = sorted((dataset_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        problems.append("no meta/episodes parquet files found")
    else:
        ep = pd.concat([pd.read_parquet(p, columns=["episode_index", "length"]) for p in ep_files])
        if ep["episode_index"].tolist() != list(range(expected_episodes)):
            problems.append("episode_index is not contiguous 0..E-1")
        if int(ep["length"].sum()) != expected_frames:
            problems.append(f"episode length sum {int(ep['length'].sum())} != {expected_frames}")

    if problems:
        raise AssertionError("Dataset validation failed: " + "; ".join(problems))

    return {"total_episodes": expected_episodes, "total_frames": expected_frames}


def is_subset_complete(
    dataset_root: Path,
    *,
    expected_episodes: int,
    cameras: Iterable[str],
) -> bool:
    """Return True if dataset_root looks finalized with the expected episode count and cameras."""
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        return False
    try:
        info = _load_json(info_path)
    except Exception:
        return False
    if int(info.get("total_episodes", -1)) != int(expected_episodes):
        return False
    features = info.get("features") or {}
    return all(CAMERA_SPECS[c].feature_key in features for c in cameras)


def _load_episode_metadata(
    npz_path: Path,
    *,
    backend: str,
    cameras: tuple[str, ...],
    fps: int,
    strict_indices: bool,
) -> tuple[str, int, dict[str, Path | None], np.ndarray, np.ndarray, int]:
    with np.load(npz_path, allow_pickle=True) as data:
        import smpl_lerobot_v3_common as common

        schema_version = _text(data["schema_version"]) if "schema_version" in data else "unknown"
        num_frames = infer_num_frames(data)
        common.validate_isaac_time_rows(data, num_frames=num_frames, npz_path=npz_path)
        video_paths = {
            cam: validate_camera(
                npz_path,
                data,
                CAMERA_SPECS[cam],
                num_frames,
                expected_fps=fps,
                strict_indices=strict_indices,
            )
            for cam in cameras
        }
        state, action, valid_ctrl = build_episode_state_action(
            backend, data, num_frames=num_frames, fps=fps
        )
    return schema_version, num_frames, video_paths, state, action, valid_ctrl


def _probe_episode_image_shape(npz_path: Path, video_paths: dict[str, Path | None], first_cam: str) -> tuple[int, int, int]:
    first_path = video_paths[first_cam]
    if first_path is not None:
        return probe_video_shape(first_path)
    with np.load(npz_path, allow_pickle=True) as data:
        rgb = np.asarray(data["vision_rgb"], dtype=np.uint8)
        return int(rgb.shape[1]), int(rgb.shape[2]), int(rgb.shape[3])


def _write_conversion_metadata(
    dataset_root: Path,
    *,
    backend: str,
    fps: int,
    cameras: tuple[str, ...],
    instruction: str,
    episode_count: int,
    total_frames: int,
    dataset_version: str | None,
) -> None:
    import smpl_lerobot_v3_common as common

    common.write_v31_protocol_metadata(dataset_root, backend_source=backend, fps=fps)
    info_path = dataset_root / "meta" / "info.json"
    info = _load_json(info_path)
    if dataset_version:
        info["dataset_version"] = dataset_version
    info["conversion"] = {
        "converter": "isaaclab_twist2_g1/tools/data_tools/convert_to_lerobot.py",
        "cameras": list(cameras),
        "episode_order": "sorted relative POSIX path inside source subset directory",
        "task_instruction": instruction,
        "episode_count": episode_count,
        "total_frames": total_frames,
        "converted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def convert_subset(
    *,
    input_dir: Path,
    output_dir: Path,
    backend: str,
    instruction: str,
    cameras: tuple[str, ...] = ("front",),
    repo_id: str | None = None,
    fps: int | None = None,
    vcodec: str = "libsvtav1",
    use_videos: bool = True,
    strict_video_frames: bool = True,
    fix_gripper_stats: bool = True,
    overwrite: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
    dataset_version: str | None = None,
) -> dict[str, Any]:
    """Convert one <task>/<backend> NPZ directory into an atomic LeRobot dataset."""
    import cv2
    import smpl_lerobot_v3_common as common
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    npz_paths = common.find_npz_files(input_dir)
    if limit is not None:
        npz_paths = npz_paths[:limit]
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files found under {input_dir}")

    resolved_fps = infer_fps(common, backend, npz_paths, fps)

    if dry_run:
        total_frames = 0
        for idx, npz_path in enumerate(npz_paths):
            _schema, num_frames, _vp, _s, _a, _vc = _load_episode_metadata(
                npz_path,
                backend=backend,
                cameras=cameras,
                fps=resolved_fps,
                strict_indices=strict_video_frames,
            )
            total_frames += num_frames
            logging.info(
                "[dry-run] %s episode %d: %d frames (%s)",
                output_dir.name, idx, num_frames, _rel_posix(npz_path, input_dir),
            )
        logging.info(
            "[dry-run] %s valid: %d episodes, %d frames, fps=%d, cameras=%s -> %s",
            output_dir.name, len(npz_paths), total_frames, resolved_fps, list(cameras), output_dir,
        )
        return {"status": "dry_run", "episodes": len(npz_paths), "frames": total_frames}

    if output_dir.exists():
        if overwrite:
            logging.warning("Removing existing dataset directory: %s", output_dir)
            shutil.rmtree(output_dir)
        elif is_subset_complete(output_dir, expected_episodes=len(npz_paths), cameras=cameras):
            logging.info("SKIP complete dataset already present: %s", output_dir)
            return {"status": "skipped", "episodes": len(npz_paths), "frames": 0}
        else:
            raise FileExistsError(
                f"{output_dir} exists but is not a complete expected dataset; pass --overwrite to replace it"
            )

    temp_dir = output_dir.with_name(output_dir.name + ".tmp_conversion")
    if temp_dir.exists():
        logging.warning("Removing stale temp directory: %s", temp_dir)
        shutil.rmtree(temp_dir)

    # Probe first episode before creating the dataset writer.
    _s0, _n0, first_vp, _st0, _ac0, _vc0 = _load_episode_metadata(
        npz_paths[0],
        backend=backend,
        cameras=cameras,
        fps=resolved_fps,
        strict_indices=strict_video_frames,
    )
    image_shape = _probe_episode_image_shape(npz_paths[0], first_vp, cameras[0])
    features = build_dataset_features(image_shape, cameras, use_videos=use_videos)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    effective_repo_id = repo_id or f"local/{output_dir.parent.name}_{output_dir.name}"
    logging.info(
        "Converting %s -> %s (%d episodes, fps=%d, cameras=%s, backend=%s)",
        input_dir, output_dir, len(npz_paths), resolved_fps, list(cameras), backend,
    )

    dataset = LeRobotDataset.create(
        repo_id=effective_repo_id,
        root=temp_dir,
        robot_type=PROTOCOL_ROBOT_TYPE,
        fps=resolved_fps,
        features=features,
        use_videos=use_videos,
        vcodec=vcodec,
    )

    episode_rows: list[dict[str, Any]] = []
    total_frames = 0
    try:
        for episode_index, npz_path in enumerate(npz_paths):
            schema_version, num_frames, video_paths, state, action, valid_ctrl = _load_episode_metadata(
                npz_path,
                backend=backend,
                cameras=cameras,
                fps=resolved_fps,
                strict_indices=strict_video_frames,
            )

            caps: dict[str, Any] = {}
            embedded_rgb: np.ndarray | None = None
            frame_indices: np.ndarray | None = None
            try:
                if any(p is None for p in video_paths.values()):
                    with np.load(npz_path, allow_pickle=True) as data:
                        embedded_rgb = np.asarray(data["vision_rgb"], dtype=np.uint8)
                        if "vision_frame_indices" in data:
                            frame_indices = np.asarray(data["vision_frame_indices"], dtype=np.int64).reshape(-1)
                        else:
                            frame_indices = np.arange(embedded_rgb.shape[0], dtype=np.int64)
                    for rgb_i, f_idx_raw in enumerate(frame_indices):
                        f_idx = int(f_idx_raw)
                        rgb = embedded_rgb[rgb_i]
                        if tuple(rgb.shape) != image_shape:
                            raise ValueError(f"{npz_path}: frame shape {rgb.shape} != {image_shape}")
                        dataset.add_frame(
                            {
                                "task": instruction,
                                CAMERA_SPECS["front"].feature_key: np.ascontiguousarray(rgb),
                                "observation.state": np.ascontiguousarray(state[f_idx]),
                                "action": np.ascontiguousarray(action[f_idx]),
                            }
                        )
                    saved_frames = int(len(frame_indices))
                else:
                    for cam in cameras:
                        cap = cv2.VideoCapture(str(video_paths[cam]))
                        if not cap.isOpened():
                            raise RuntimeError(f"Failed to open video: {video_paths[cam]}")
                        caps[cam] = cap

                    if strict_video_frames:
                        for frame_i in range(num_frames):
                            frame_dict: dict[str, Any] = {"task": instruction}
                            for cam in cameras:
                                ok, bgr = caps[cam].read()
                                if not ok or bgr is None:
                                    raise ValueError(
                                        f"{npz_path}: {cam} video ended at frame {frame_i}/{num_frames}"
                                    )
                                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                                if tuple(rgb.shape) != image_shape:
                                    raise ValueError(
                                        f"{npz_path}: {cam} frame shape {rgb.shape} != {image_shape}"
                                    )
                                frame_dict[CAMERA_SPECS[cam].feature_key] = np.ascontiguousarray(rgb)
                            frame_dict["observation.state"] = np.ascontiguousarray(state[frame_i])
                            frame_dict["action"] = np.ascontiguousarray(action[frame_i])
                            dataset.add_frame(frame_dict)

                        for cam in cameras:
                            ok, _ = caps[cam].read()
                            if ok:
                                raise ValueError(
                                    f"{npz_path}: {cam} video has more than num_frames={num_frames} frames"
                                )
                        saved_frames = num_frames
                    else:
                        with np.load(npz_path, allow_pickle=True) as data:
                            cam0 = CAMERA_SPECS[cameras[0]]
                            if cam0.frame_index_key in data:
                                frame_indices = np.asarray(data[cam0.frame_index_key], dtype=np.int64).reshape(-1)
                            else:
                                frame_indices = np.arange(num_frames, dtype=np.int64)
                        saved_frames = 0
                        for f_idx_raw in frame_indices:
                            f_idx = int(f_idx_raw)
                            frame_dict = {"task": instruction}
                            ended = False
                            for cam in cameras:
                                ok, bgr = caps[cam].read()
                                if not ok or bgr is None:
                                    ended = True
                                    break
                                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                                if tuple(rgb.shape) != image_shape:
                                    raise ValueError(
                                        f"{npz_path}: {cam} frame shape {rgb.shape} != {image_shape}"
                                    )
                                frame_dict[CAMERA_SPECS[cam].feature_key] = np.ascontiguousarray(rgb)
                            if ended:
                                break
                            frame_dict["observation.state"] = np.ascontiguousarray(state[f_idx])
                            frame_dict["action"] = np.ascontiguousarray(action[f_idx])
                            dataset.add_frame(frame_dict)
                            saved_frames += 1
            finally:
                for cap in caps.values():
                    cap.release()

            if saved_frames == 0:
                logging.warning("Skip empty episode: %s", npz_path)
                dataset.clear_episode_buffer(delete_images=True)
                continue

            dataset.save_episode()
            total_frames += saved_frames
            row: dict[str, Any] = {
                "episode_index": len(episode_rows),
                "source": _rel_posix(npz_path, input_dir),
                "num_frames": saved_frames,
                "source_schema": schema_version,
                "camera_count": len(cameras),
            }
            if backend == "mimic_lite":
                row["mimic_controller_valid_frames"] = int(valid_ctrl)
            episode_rows.append(row)

            if episode_index == 0 or (episode_index + 1) % 10 == 0 or episode_index + 1 == len(npz_paths):
                logging.info(
                    "  %s %d/%d episodes, %d frames, last_length=%d",
                    output_dir.name, episode_index + 1, len(npz_paths), total_frames, saved_frames,
                )
    except BaseException:
        try:
            dataset.finalize()
        except Exception:
            pass
        logging.exception("Conversion failed for %s; partial output kept at: %s", output_dir, temp_dir)
        raise

    dataset.finalize()

    _write_conversion_metadata(
        temp_dir,
        backend=backend,
        fps=resolved_fps,
        cameras=cameras,
        instruction=instruction,
        episode_count=len(episode_rows),
        total_frames=total_frames,
        dataset_version=dataset_version,
    )
    if fix_gripper_stats:
        patch_gripper_action_stats(temp_dir)

    (temp_dir / "meta" / "episode_sources.json").write_text(
        json.dumps(episode_rows, indent=2) + "\n", encoding="utf-8"
    )
    validate_dataset(
        temp_dir,
        cameras=cameras,
        backend=backend,
        instruction=instruction,
        expected_episodes=len(episode_rows),
        expected_frames=total_frames,
        fps=resolved_fps,
    )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    temp_dir.rename(output_dir)
    logging.info(
        "SAVED %s: %d episodes, %d frames, cameras=%s",
        output_dir, len(episode_rows), total_frames, list(cameras),
    )
    return {"status": "saved", "episodes": len(episode_rows), "frames": total_frames}
