"""Protocol constants, task instructions, and camera specifications for refpose_v3_1."""

from __future__ import annotations

from dataclasses import dataclass

BACKENDS: tuple[str, ...] = ("sonic", "twist2", "mimic_lite")

PROTOCOL_ROBOT_TYPE = "unitree_g1_refpose_v3_1"
DEFAULT_FPS = 50
STATE_DIM = 64
ACTION_DIM = 40

TASK_INSTRUCTIONS: dict[str, str] = {
    "HOI_double_desk": "Put the hammer from the right table into the basket on the left table.",
    "HOI_football": "Kick the football into the goal.",
    "HOI_grap_cup": "Place the orange drink can on the table into the basket on the tea table.",
    "HOI_pp_box": "Move the box from the table onto the shelf.",
    "HSI_boxing": "Strike the green markers on the punching bag.",
    "HSI_open_door": "Open the door.",
    "HSI_sit_sofa": "Sit on the sofa.",
    "HSI_vision_navi": "Avoid obstacles and move to the yellow marked area.",
}

TASK_ALIASES: dict[str, str] = {
    "HOI_football_v2": "HOI_football",
    "HOI_grapcup": "HOI_grap_cup",
}


@dataclass(frozen=True)
class CameraSpec:
    name: str
    feature_key: str
    path_key: str
    count_key: str
    fps_key: str
    frame_index_key: str


CAMERA_SPECS: dict[str, CameraSpec] = {
    "front": CameraSpec(
        name="front",
        feature_key="observation.images.front",
        path_key="vision_rgb_video_path",
        count_key="vision_rgb_video_num_frames",
        fps_key="vision_rgb_video_fps",
        frame_index_key="vision_frame_indices",
    ),
    "left_wrist": CameraSpec(
        name="left_wrist",
        feature_key="observation.images.left_wrist",
        path_key="vision_left_wrist_rgb_video_path",
        count_key="vision_left_wrist_rgb_video_num_frames",
        fps_key="vision_left_wrist_rgb_video_fps",
        frame_index_key="vision_left_wrist_frame_indices",
    ),
    "right_wrist": CameraSpec(
        name="right_wrist",
        feature_key="observation.images.right_wrist",
        path_key="vision_right_wrist_rgb_video_path",
        count_key="vision_right_wrist_rgb_video_num_frames",
        fps_key="vision_right_wrist_rgb_video_fps",
        frame_index_key="vision_right_wrist_frame_indices",
    ),
}

DEFAULT_CAMERAS: tuple[str, ...] = ("front",)


def canonical_task_name(name: str) -> str:
    """Resolve legacy task directory aliases to their canonical name."""
    cleaned = name.strip()
    return TASK_ALIASES.get(cleaned, cleaned)


def parse_camera_list(raw: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Validate and normalize a camera specification into a deduplicated tuple."""
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    cameras: list[str] = []
    for item in items:
        cam = item.strip()
        if not cam:
            continue
        if cam not in CAMERA_SPECS:
            valid = ", ".join(CAMERA_SPECS)
            raise ValueError(f"Unknown camera {cam!r}; expected one of: {valid}")
        if cam not in cameras:
            cameras.append(cam)
    if not cameras:
        raise ValueError("At least one camera must be specified")
    return tuple(cameras)
