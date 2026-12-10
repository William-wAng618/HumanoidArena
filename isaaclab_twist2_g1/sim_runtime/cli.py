"""CLI parsing, routing normalisation, and pre-import environment setup."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from task_runtime_profiles import (
    apply_task_runtime_profile,
    read_replay_recording_timestamp_us,
    resolve_recording_aware_asset_layout,
    resolve_recording_aware_profile,
)

logger = logging.getLogger(__name__)

WHOLEBODY_ACTION_SOURCES = frozenset(
    {"twist2_wholebody", "sonic_wholebody", "mimic_lite_wholebody"}
)
GMT_BACKENDS = frozenset(
    {"twist2", "sonic", "sonic_joint29", "sonic_low_latency", "mimic_lite"}
)

ROUTE_MAP: dict[tuple[str, str], str] = {
    ("pico_twist2", "twist2"): "twist2_wholebody",
    ("pico_sonic", "sonic"): "sonic_wholebody",
    ("pico_sonic", "sonic_low_latency"): "sonic_wholebody",
    ("pico_twist2", "sonic_joint29"): "sonic_wholebody",
    ("pico_mimic_lite", "mimic_lite"): "mimic_lite_wholebody",
    ("vla", "twist2"): "twist2_wholebody",
    ("vla", "sonic"): "sonic_wholebody",
    ("vla", "sonic_low_latency"): "sonic_wholebody",
    ("vla", "sonic_joint29"): "sonic_wholebody",
    ("vla", "mimic_lite"): "mimic_lite_wholebody",
    ("replay", "twist2"): "twist2_wholebody",
    ("replay", "sonic"): "sonic_wholebody",
    ("replay", "sonic_low_latency"): "sonic_wholebody",
    ("replay", "sonic_joint29"): "sonic_wholebody",
    ("replay", "mimic_lite"): "mimic_lite_wholebody",
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Read-only runtime decisions derived from the normalised CLI arguments."""

    is_local_gmt_replay: bool
    is_legacy_json_replay: bool
    use_live_io: bool
    use_wholebody: bool
    input_guard_backend: str | None


def build_parser(
    project_root: Path,
    add_app_launcher_args: Callable[[argparse.ArgumentParser], None],
) -> argparse.ArgumentParser:
    repo_root = project_root.parent
    default_twist2_model = os.environ.get(
        "TWIST2_MODEL_PATH",
        str(repo_root / "TWIST2" / "assets" / "ckpts" / "twist2_1017_20k.onnx"),
    )
    default_smplx_model = os.environ.get("SMPLX_MODEL_PATH", "")

    parser = argparse.ArgumentParser(description="Unitree Simulation")

    g_task = parser.add_argument_group("Task & Control Routing")
    g_task.add_argument("--task", type=str, default="Isaac-PickPlace-G129-Head-Waist-Fix", help="task name")
    g_task.add_argument(
        "--env_config_yaml",
        type=str,
        default="",
        help="YAML file with env config overrides. Relative paths resolve under tasks/common_env_config.",
    )
    g_task.add_argument(
        "--action_source",
        type=str,
        default="dds",
        choices=[
            "dds",
            "file",
            "trajectory",
            "policy",
            "replay",
            "twist2_wholebody",
            "sonic_wholebody",
            "mimic_lite_wholebody",
        ],
        help="Action source",
    )
    g_task.add_argument(
        "--input_source",
        type=str,
        default="",
        choices=["", "pico_twist2", "pico_sonic", "pico_mimic_lite", "vla", "replay"],
        help="Optional high-level input source alias",
    )
    g_task.add_argument(
        "--gmt_backend",
        type=str,
        default="",
        choices=["", "twist2", "sonic", "sonic_joint29", "sonic_low_latency", "mimic_lite"],
        help="Optional GMT backend alias",
    )
    g_task.add_argument(
        "--replay_file",
        type=str,
        default="",
        help="Path to local replay npz. When set, the selected backend provider replays frames locally.",
    )
    g_task.add_argument(
        "--replay_mode",
        type=str,
        default="inference_replay",
        choices=["direct", "inference", "direct_replay", "inference_replay"],
        help=(
            "Replay mode: direct_replay/direct uses recorded targets, "
            "inference_replay/inference reruns the backend model."
        ),
    )
    g_task.add_argument(
        "--replay_loop",
        action="store_true",
        default=False,
        help="Loop local replay frames when reaching the end of the npz.",
    )
    g_task.add_argument(
        "--task_runtime_profile",
        "--task-runtime-profile",
        type=str,
        default="auto",
        choices=["auto", "inference", "replay_compat"],
        help=("Task-specific runtime profile. 'auto' selects defaults from task + replay/rerecord context."),
    )
    g_task.add_argument("--robot_type", type=str, default="unitree_g1_rotlocal_v3", help="robot type")
    g_task.add_argument("--model_path", type=str, default=default_twist2_model, help="model path")
    g_task.add_argument("--enable_wholebody_dds", action="store_true", default=False, help="enable wh dds")
    g_task.add_argument("--seed", type=int, default=None, help="random seed for reproducibility (default: None)")

    g_sonic = parser.add_argument_group("SONIC Backend")
    g_sonic.add_argument("--sonic_pose_source", type=str, default="redis", choices=["redis", "zmq"],
                         help="Transport used by SonicActionProvider for Pico pose input")
    g_sonic.add_argument("--sonic_zmq_host", type=str, default="localhost",
                         help="ZMQ host for SONIC pose topic (pico_manager_thread_server)")
    g_sonic.add_argument("--sonic_zmq_port", type=int, default=5556, help="ZMQ port for SONIC pose topic")
    g_sonic.add_argument("--sonic_redis_host", type=str, default="localhost", help="Redis host for SONIC pose data")
    g_sonic.add_argument("--sonic_redis_port", type=int, default=6379, help="Redis port for SONIC pose data")
    g_sonic.add_argument("--sonic_encoder_path", type=str, default="", help="Path to GEAR-SONIC encoder ONNX model")
    g_sonic.add_argument("--sonic_decoder_path", type=str, default="", help="Path to GEAR-SONIC decoder ONNX model")
    g_sonic.add_argument(
        "--sonic_input_timeout_s",
        type=float,
        default=0.25,
        help=(
            "Seconds without a fresh SONIC pose frame before holding the default standing pose; 0 disables the guard"
        ),
    )

    g_vla = parser.add_argument_group("VLA Backend")
    g_vla.add_argument("--language_instruction", type=str, default="", help="Language instruction for VLA")
    g_vla.add_argument("--lerobot_policy_path", type=str, default="",
                       help="Path to a LeRobot pretrained_model directory")
    g_vla.add_argument("--lerobot_policy_device", type=str, default="",
                       help="Inference device for LeRobot policy. Defaults to --device when empty.")
    g_vla.add_argument("--lerobot_gripper_threshold", type=float, default=0.5,
                       help="Threshold for binarizing LeRobot grip outputs in vla mode")
    g_vla.add_argument("--lerobot_server_url", type=str, default="",
                       help="HTTP(S) endpoint for remote LeRobot VLA inference")
    g_vla.add_argument("--lerobot_server_timeout", type=float, default=5.0,
                       help="Timeout in seconds for LeRobot HTTP(S) inference requests")
    g_vla.add_argument("--lerobot_server_verify_ssl", action="store_true", default=False,
                       help="Verify TLS certificates for LeRobot HTTPS connections")
    g_vla.add_argument("--smplx_model_path", type=str, default=default_smplx_model,
                       help="Path to SMPL-X model files")
    g_vla.add_argument("--human_height", type=float, default=1.75, help="Human height in meters for GMR scaling")
    g_vla.add_argument("--twist2_model_path", type=str, default="",
                       help="TWIST2 policy used downstream of VLA. Defaults to --model_path when empty.")
    g_vla.add_argument("--video_save_dir", type=str, default="./videos/vla", help="Directory to save VLA videos")
    g_vla.add_argument("--video_fps", type=int, default=30, help="Video frame rate for VLA recording")
    g_vla.add_argument(
        "--enable_smpl_vis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable SMPL visualization for VLA video recording",
    )

    g_mimic = parser.add_argument_group("MimicLite Backend")
    g_mimic.add_argument("--mimic_lite_onnx_path", type=str, default="",
                         help="Path to exported MimicLite ONNX policy")
    g_mimic.add_argument("--mimic_lite_yaml_path", type=str, default="",
                         help="Path to exported MimicLite deploy YAML")
    g_mimic.add_argument("--mimic_lite_redis_host", type=str, default="localhost",
                         help="Redis host for MimicLite GMR reference input")
    g_mimic.add_argument("--mimic_lite_redis_port", type=int, default=6379,
                         help="Redis port for MimicLite GMR reference input")

    g_dds = parser.add_argument_group("Hands DDS & Scene Augments")
    g_dds.add_argument("--enable_dex1_dds", action="store_true", help="enable gripper DDS")
    g_dds.add_argument("--enable_dex3_dds", action="store_true", help="enable dexterous hand DDS")
    g_dds.add_argument("--enable_inspire_dds", action="store_true", help="enable inspire hand DDS")
    g_dds.add_argument("--modify_light", action="store_true", default=False, help="modify light")
    g_dds.add_argument("--modify_camera", action="store_true", default=False, help="modify camera")

    g_replay = parser.add_argument_group("Replay & Recording")
    g_replay.add_argument("--record_during_replay", action="store_true", default=False,
                          help=("Re-record a fresh episode while replaying an input npz; "
                                "disabled by default to preserve legacy replay behavior"))
    g_replay.add_argument("--exit_when_replay_complete", action="store_true", default=False,
                          help="Stop the main loop after replay reaches EOF (useful for batch replay/rerecord jobs)")
    g_replay.add_argument("--recording_save_dir", type=str, default="./recording_data",
                          help="directory to save recording data")
    g_replay.add_argument("--auto_start_recording", action="store_true", default=False,
                          help="Automatically start recording on startup (for testing from-reset reproducibility)")
    g_replay.add_argument("--recording_save_workers", type=int, default=10,
                          help="max concurrent background save workers (keep low to avoid CPU contention)")
    g_replay.add_argument("--recording_save_queue_size", type=int, default=10,
                          help="max queued save jobs before producer blocks")
    g_replay.add_argument("--max_steps", type=int, default=0,
                          help="Stop after this many main-loop control steps; 0 keeps the legacy infinite loop")
    g_replay.add_argument("--eval_video_path", type=str, default="",
                          help="Optional mp4 path for an eval recording assembled from camera rgb frames")
    g_replay.add_argument("--eval_video_camera", type=str, default="front",
                          choices=["front", "world"],
                          help=("Camera to record for --eval_video_path. 'front' is the robot-mounted "
                                "front_camera; 'world' is the scene's third-person view. "
                                "'world' implies --enable_world_camera."))
    g_replay.add_argument("--file_path", type=str, default="", help="file path (when action_source=file)")
    g_replay.add_argument("--generate_data_dir", type=str, default="./data", help="save data dir")
    g_replay.add_argument("--generate_data", action="store_true", default=False, help="generate data")
    g_replay.add_argument("--rerun_log", action="store_true", default=False, help="rerun log")
    g_replay.add_argument("--replay_data", action="store_true", default=False, help="replay data")

    g_cam = parser.add_argument_group("Cameras & Image Streaming")
    g_cam.add_argument(
        "--image_transport",
        type=str,
        default="zmq",
        choices=["zmq", "redis", "dds", "xrobot"],
        help="image transport for streaming (zmq/redis/dds/xrobot)",
    )
    g_cam.add_argument("--image_fps", type=int, default=30, help="image streaming fps cap")
    g_cam.add_argument("--image_zmq_port", type=int, default=5555, help="ZMQ port for image streaming")
    g_cam.add_argument("--image_redis_host", type=str, default="localhost", help="Redis host for image streaming")
    g_cam.add_argument("--image_redis_port", type=int, default=6379, help="Redis port for image streaming")
    g_cam.add_argument("--image_redis_db", type=int, default=0, help="Redis db for image streaming")
    g_cam.add_argument(
        "--image_redis_key_prefix",
        type=str,
        default="isaac_image",
        help="Redis key prefix for image streaming",
    )
    g_cam.add_argument(
        "--image_redis_channel",
        type=str,
        default="",
        help="Redis pubsub channel (optional) for image streaming",
    )
    g_cam.add_argument("--image_dds_topic", type=str, default="rt/isaac_image", help="DDS topic for image streaming")
    g_cam.add_argument("--image_xrobot_host", type=str, default="172.20.10.2", help="XRobot/Pico IP for image streaming")
    g_cam.add_argument("--image_xrobot_port", type=int, default=12345, help="XRobot/Pico port for image streaming")
    g_cam.add_argument("--image_xrobot_bitrate", type=int, default=4000000, help="XRobot/Pico H264 bitrate (bps)")
    g_cam.add_argument("--image_xrobot_ffmpeg", type=str, default="", help="ffmpeg path for XRobot streaming")
    g_cam.add_argument("--enable_world_camera", action="store_true", default=False,
                       help="enable world camera (third-person view)")
    g_cam.add_argument(
        "--enable_perspective_camera",
        action="store_true",
        default=False,
        help="alias for --enable_world_camera; enables /World/PerspectiveCamera",
    )
    g_cam.add_argument("--world_camera_port", type=int, default=5556, help="ZMQ port for world camera streaming")
    g_cam.add_argument(
        "--enable_wrist_cameras",
        action="store_true",
        default=False,
        help="enable left/right wrist camera sensors and streams",
    )
    g_cam.add_argument(
        "--disable_front_camera",
        "--disable-front-camera",
        action="store_true",
        default=False,
        help="disable the front camera sensor and stream even when camera rendering is enabled",
    )
    g_cam.add_argument(
        "--disable_wrist_cameras",
        "--disable-wrist-cameras",
        action="store_true",
        default=False,
        help="disable left/right wrist camera sensors and streams",
    )
    g_cam.add_argument("--left_wrist_camera_port", type=int, default=5557, help="ZMQ port for left wrist camera streaming")
    g_cam.add_argument("--right_wrist_camera_port", type=int, default=5558, help="ZMQ port for right wrist camera streaming")
    g_cam.add_argument(
        "--viewport_camera",
        type=str,
        default="world",
        choices=["world", "front", "auto"],
        help="GUI viewport camera preference: world third-person, front robot camera, or auto.",
    )

    g_rt = parser.add_argument_group("Runtime & Profiling")
    g_rt.add_argument("--step_hz", type=int, default=500, help="control frequency")
    g_rt.add_argument("--stats_interval", type=float, default=10.0, help="statistics print interval (seconds)")
    g_rt.add_argument("--enable_profiling", action=argparse.BooleanOptionalAction, default=True,
                      help="enable performance analysis")
    g_rt.add_argument("--profile_interval", type=int, default=500, help="performance analysis report interval (steps)")
    g_rt.add_argument("--setpgrp", action="store_true", default=False, help="detach to a new process group")

    add_app_launcher_args(parser)
    return parser


def _normalize_control_routing(args: argparse.Namespace) -> None:
    """Map the high-level (input_source, gmt_backend) pair back to action_source."""
    if args.input_source and args.gmt_backend:
        mapped = ROUTE_MAP.get((args.input_source, args.gmt_backend))
        if mapped is None:
            raise ValueError(
                f"Unsupported input/gmt route: input_source={args.input_source}, "
                f"gmt_backend={args.gmt_backend}"
            )
        args.action_source = mapped
    elif args.action_source == "sonic_wholebody":
        args.input_source = args.input_source or "pico_sonic"
        args.gmt_backend = args.gmt_backend or "sonic"
    elif args.action_source == "twist2_wholebody":
        args.input_source = args.input_source or "pico_twist2"
        args.gmt_backend = args.gmt_backend or "twist2"
    elif args.action_source == "mimic_lite_wholebody":
        args.input_source = args.input_source or "pico_mimic_lite"
        args.gmt_backend = args.gmt_backend or "mimic_lite"
    elif args.action_source == "replay":
        args.input_source = args.input_source or "replay"
        if args.gmt_backend == "twist2":
            args.action_source = "twist2_wholebody"
        elif args.gmt_backend in ("sonic", "sonic_low_latency", "sonic_joint29"):
            args.action_source = "sonic_wholebody"
        elif args.gmt_backend == "mimic_lite":
            args.action_source = "mimic_lite_wholebody"

    # Legacy JSON replay keeps action_source=replay unless a local GMT replay was requested.
    is_local_gmt_replay = (
        bool(args.replay_file) and args.input_source == "replay" and args.gmt_backend in GMT_BACKENDS
    )
    if args.replay_data and not is_local_gmt_replay:
        args.action_source = "replay"
    elif args.action_source not in WHOLEBODY_ACTION_SOURCES and (
        "Wholebody" in args.task or args.enable_wholebody_dds
    ):
        args.action_source = "twist2_wholebody"
        args.input_source = args.input_source or "pico_twist2"
        args.gmt_backend = args.gmt_backend or "twist2"

    if args.action_source == "twist2_wholebody":
        args.enable_wholebody_dds = True


def _resolve_input_guard_backend(args: argparse.Namespace) -> str | None:
    """Return the backend that should publish input-ready pings, or None."""
    if args.input_source == "replay" or args.replay_file:
        return None
    # An explicit gmt_backend always wins, otherwise sonic_joint29 would be
    # shadowed by the sonic_wholebody branch below.
    if args.gmt_backend in GMT_BACKENDS:
        return args.gmt_backend
    fallback = {
        "twist2_wholebody": "twist2",
        "sonic_wholebody": "sonic",
        "mimic_lite_wholebody": "mimic_lite",
    }
    return fallback.get(args.action_source)


def _validate_args(args: argparse.Namespace) -> None:
    """Reject mutually exclusive or inconsistent argument combinations."""
    enabled_hands = sum(
        bool(flag) for flag in (args.enable_dex1_dds, args.enable_dex3_dds, args.enable_inspire_dds)
    )
    if enabled_hands > 1:
        raise ValueError(
            "enable_dex1_dds, enable_dex3_dds and enable_inspire_dds are mutually exclusive; "
            "enable at most one of them."
        )

    if args.record_during_replay and not (args.input_source == "replay" or args.replay_file):
        raise ValueError(
            "--record_during_replay requires replay input (--replay_file or --input_source replay)"
        )

    if args.input_source == "vla":
        if args.gmt_backend and args.gmt_backend not in GMT_BACKENDS:
            raise ValueError(f"Unsupported --gmt_backend for VLA: {args.gmt_backend}")
        if not args.lerobot_server_url and not args.lerobot_policy_path:
            raise ValueError(
                "--lerobot_server_url or --lerobot_policy_path is required when input_source=vla"
            )
        if float(args.human_height) <= 0.0:
            raise ValueError("--human_height must be positive when input_source=vla")


def parse_and_prepare_args(
    project_root: Path,
    add_app_launcher_args: Callable[[argparse.ArgumentParser], None],
) -> tuple[argparse.Namespace, RuntimeConfig]:
    """Parse argv, normalise routing, and compute the runtime config."""
    parser = build_parser(project_root, add_app_launcher_args)
    args = parser.parse_args()

    # Camera flag normalisation.
    if args.enable_perspective_camera:
        args.enable_world_camera = True
    # Recording the third-person view needs the world camera in the scene.
    if getattr(args, "eval_video_camera", "front") == "world" and not args.enable_world_camera:
        logger.info("eval_video_camera=world; enabling the world camera")
        args.enable_world_camera = True
    if args.disable_wrist_cameras and args.enable_wrist_cameras:
        logger.info("disable_wrist_cameras overrides enable_wrist_cameras")
        args.enable_wrist_cameras = False
    if (args.enable_world_camera or args.enable_wrist_cameras) and not getattr(args, "enable_cameras", False):
        logger.info("Extra cameras requested; forcing enable_cameras=True")
        args.enable_cameras = True

    # Task runtime profile (recording-aware).
    requested_profile = args.task_runtime_profile
    resolved_profile = resolve_recording_aware_profile(args.task, args.replay_file, requested_profile)
    if resolved_profile != requested_profile:
        logger.info(
            "task_runtime_profile auto-selected: %s -> %s (recording_timestamp_us=%s)",
            requested_profile,
            resolved_profile,
            read_replay_recording_timestamp_us(args.replay_file),
        )
        args.task_runtime_profile = resolved_profile
    apply_task_runtime_profile(args)

    _normalize_control_routing(args)
    _validate_args(args)

    is_local_gmt_replay = (
        bool(args.replay_file) and args.input_source == "replay" and args.gmt_backend in GMT_BACKENDS
    )
    is_legacy_json_replay = bool(args.replay_data) and not is_local_gmt_replay
    # use_wholebody controls step rate and the RL action path only. A legacy
    # --replay_data run keeps action_source=replay for the provider, but the task
    # is still a whole-body task, so the policy rate must still apply.
    use_wholebody = args.action_source in WHOLEBODY_ACTION_SOURCES or (
        "Wholebody" in args.task or args.enable_wholebody_dds
    )
    runtime_cfg = RuntimeConfig(
        is_local_gmt_replay=is_local_gmt_replay,
        is_legacy_json_replay=is_legacy_json_replay,
        use_live_io=not is_local_gmt_replay and not is_legacy_json_replay,
        use_wholebody=use_wholebody,
        input_guard_backend=_resolve_input_guard_backend(args),
    )
    return args, runtime_cfg


def apply_pre_import_environment(args: argparse.Namespace) -> None:
    """Set every environment variable read while `import tasks` runs.

    The scene config classes read these at module import time, so this must run
    before `import tasks` and before any task module is touched.
    """
    layout = resolve_recording_aware_asset_layout(args.task, args.replay_file)
    if layout:
        for key, value in layout.items():
            os.environ[key] = value
        logger.info("Recording-aware asset layout applied: %s", ", ".join(f"{k}={v}" for k, v in layout.items()))

    # Bind the MimicLite-aligned PD actuator config before task modules are imported.
    # Training-side PD from mimic-lite/assets/g1.py:
    #   stiffness = armature * (10*2*pi)^2, damping = 2*2*armature*(10*2*pi), friction=0.01
    # Other backends keep G129_CFG_WITH_DEX3_WHOLEBODY.
    if args.gmt_backend == "mimic_lite" or args.action_source == "mimic_lite_wholebody":
        os.environ["MIMIC_LITE_ROBOT_CFG"] = "1"
        logger.info("MIMIC_LITE_ROBOT_CFG=1 (BeyondMimic PD actuator config)")