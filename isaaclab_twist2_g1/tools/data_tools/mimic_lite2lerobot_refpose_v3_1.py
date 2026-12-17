#!/usr/bin/env python
"""Convert MimicLite IsaacLab recordings into LeRobot refpose v3.1 data.

The refpose v3.1 action for MimicLite is the same construction the SONIC
converter uses: anchor the episode at the first reference pose, express the
reference rotation and root displacement in that episode frame, and take the
canonical 29D joint target from the recorded reference joints.

MimicLite stores those reference fields under human_raw_* names, so a thin
adapter maps them onto the SONIC field names and the shared builder is reused
verbatim. That keeps one implementation of the protocol.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from smpl_lerobot_v3_common import (
    SCHEMA_VERSION,
    build_features,
    build_sonic_rotlocal_v3_actions,
    extract_canonical_state_v3,
    find_npz_files,
    infer_sonic_fps,
    inspect_image_shape,
    load_vision_rgb_and_indices,
    normalize_task,
    prepare_output_root,
    validate_isaac_time_rows,
    validate_video_frame_indices,
    write_v31_protocol_metadata,
)

MIMIC_TO_SONIC_ALIASES = {
    "human_body_pos": "human_raw_body_pos",
    "human_body_quat_w": "human_raw_body_quat_w",
    "human_joint_pos": "human_raw_joint_pos",
}


class MimicAsSonicView:
    """Expose MimicLite reference fields under the SONIC names."""

    def __init__(self, data: np.lib.npyio.NpzFile):
        self._data = data

    def __contains__(self, key: str) -> bool:
        if key in MIMIC_TO_SONIC_ALIASES:
            return MIMIC_TO_SONIC_ALIASES[key] in self._data
        return key in self._data

    def __getitem__(self, key: str):
        if key in MIMIC_TO_SONIC_ALIASES:
            alias = MIMIC_TO_SONIC_ALIASES[key]
            if alias in self._data:
                return self._data[alias]
        return self._data[key]

    def get(self, key: str, default=None):
        if key in self:
            return self[key]
        return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MimicLite IsaacLab recordings into LeRobot refpose v3.1 data."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, default="local/mimic_lite_refpose_v3_1")
    parser.add_argument("--robot-type", type=str, default="unitree_g1_refpose_v3_1")
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--use-images", action="store_true")
    parser.set_defaults(strict_video_frames=True)
    parser.add_argument("--strict-video-frames", dest="strict_video_frames",
                        action="store_true")
    parser.add_argument("--allow-missing-video-frames", dest="strict_video_frames",
                        action="store_false")
    # Accepted for CLI compatibility with the older MimicLite converter.
    parser.add_argument("--instruction", type=str, default=None)
    parser.add_argument("--align-heading-targets", dest="align", action="store_true")
    parser.add_argument("--no-align-heading-targets", dest="align", action="store_false")
    parser.add_argument("--fix-gripper", dest="fix_gripper", action="store_true")
    parser.add_argument("--no-fix-gripper", dest="fix_gripper", action="store_false")
    parser.set_defaults(align=False, fix_gripper=True)
    parser.add_argument("--min-frames", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    npz_paths = find_npz_files(input_root)
    if args.limit is not None:
        npz_paths = npz_paths[: args.limit]
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files found under {input_root}")

    fps = infer_sonic_fps(npz_paths, args.fps)
    image_shape = inspect_image_shape(npz_paths)
    features = build_features(image_shape=image_shape, use_videos=not args.use_images)
    prepare_output_root(output_root, overwrite=args.overwrite)

    logging.info("Found %d MimicLite episodes under %s", len(npz_paths), input_root)
    logging.info("Using schema=%s fps=%d image_shape=%s", SCHEMA_VERSION, fps, image_shape)

    if args.dry_run:
        return

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=output_root,
        robot_type=args.robot_type,
        fps=fps,
        features=features,
        use_videos=not args.use_images,
    )

    total_frames = 0
    converted = 0
    try:
        for episode_index, npz_path in enumerate(npz_paths, start=1):
            with np.load(npz_path, allow_pickle=True) as data:
                qpos = np.asarray(data["robot_qpos_before_decimation"], dtype=np.float32)
                qvel = np.asarray(data["robot_qvel_before_decimation"], dtype=np.float32)
                root_orientation = np.asarray(data["robot_root_orientation"], dtype=np.float32)
                if qpos.ndim != 2 or qpos.shape[1] != 29:
                    raise ValueError(f"{npz_path} unexpected qpos shape: {qpos.shape}")
                if qpos.shape[0] < args.min_frames:
                    continue

                validate_isaac_time_rows(data, num_frames=qpos.shape[0], npz_path=npz_path)
                vision_rgb, vision_frame_indices = load_vision_rgb_and_indices(data, npz_path)
                validate_video_frame_indices(
                    vision_frame_indices, num_frames=qpos.shape[0],
                    npz_path=npz_path, strict=args.strict_video_frames,
                )

                obs_state = extract_canonical_state_v3(
                    root_orientation=root_orientation, joint_pos=qpos, joint_vel=qvel,
                )
                action = build_sonic_rotlocal_v3_actions(
                    MimicAsSonicView(data),
                    num_frames=qpos.shape[0],
                    robot_root_orientation=root_orientation,
                )
                if action.shape != (qpos.shape[0], 40):
                    raise ValueError(f"{npz_path} unexpected action shape: {action.shape}")
                if obs_state.shape != (qpos.shape[0], 64):
                    raise ValueError(f"{npz_path} unexpected state shape: {obs_state.shape}")

                task = normalize_task(data.get("task"), npz_path, input_root)
                frames = 0
                for rgb_index, frame_index_raw in enumerate(vision_frame_indices):
                    frame_index = int(frame_index_raw)
                    dataset.add_frame({
                        "task": task,
                        "observation.images.front": np.ascontiguousarray(vision_rgb[rgb_index]),
                        "observation.state": np.ascontiguousarray(obs_state[frame_index]),
                        "action": np.ascontiguousarray(action[frame_index]),
                    })
                    frames += 1

            if frames == 0:
                dataset.clear_episode_buffer(delete_images=True)
                continue
            dataset.save_episode()
            total_frames += frames
            converted += 1
            logging.info("[%d/%d] saved %s with %d frames",
                         episode_index, len(npz_paths),
                         npz_path.relative_to(input_root), frames)
    finally:
        dataset.finalize()

    write_v31_protocol_metadata(output_root, backend_source="mimic_lite", fps=fps)
    logging.info("Finished v3.1 conversion: %d episodes, %d frames.", converted, total_frames)


if __name__ == "__main__":
    main()
