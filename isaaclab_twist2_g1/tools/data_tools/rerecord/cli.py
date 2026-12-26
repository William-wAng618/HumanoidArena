"""Unified CLI entrypoint for multicam rerecording (sonic / twist2 / mimic_lite / auto)."""

from __future__ import annotations

import argparse
from typing import Sequence

from .discovery import discover_jobs
from .registry import BACKENDS
from .runner import BatchConfig, run_rerecord_batch
from .worker import (
    DEFAULT_IMAGE_DDS_TOPIC,
    DEFAULT_IMAGE_REDIS_KEY_PREFIX,
    DEFAULT_IMAGE_XROBOT_PORT_BASE,
    DEFAULT_SHM_PREFIX,
    build_subprocess_env,
    resolve_python_bin,
    resolve_robot_usd_override,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified multicam rerecord runner for SONIC, TWIST2, and MimicLite episodes."
    )
    parser.add_argument(
        "source_roots",
        nargs="+",
        help="One or more episode .npz files or directories containing source .npz recordings.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", *BACKENDS.keys()),
        help="Recording backend. 'auto' detects per episode from schema/keys/path.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="",
        help="Explicit output root directory. Defaults to <source_root><output_suffix>.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="_multicam_rerecord",
        help="Suffix appended beside each source root when --output-root is omitted.",
    )
    parser.add_argument(
        "--env-config-yaml",
        type=str,
        default="",
        help="Override env_config YAML for every job instead of task-based resolution.",
    )
    parser.add_argument(
        "--python-bin",
        type=str,
        default="auto",
        help="Python interpreter used to launch sim_main.py (defaults to $UNITREE_SIM_PYTHON or current).",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--robot-type", type=str, default="g129")
    parser.add_argument(
        "--robot-collider-mode",
        type=str,
        default="box",
        choices=("box", "fourpoints", "default"),
    )
    parser.add_argument("--robot-usd-override", type=str, default="")
    parser.add_argument(
        "--replay-mode",
        type=str,
        default="",
        choices=("", "direct", "inference", "direct_replay", "inference_replay"),
        help="Override backend default replay mode.",
    )
    parser.add_argument(
        "--task-runtime-profile",
        type=str,
        default="auto",
        choices=("auto", "inference", "replay_compat"),
    )
    parser.add_argument("--sonic-encoder-path", type=str, default="")
    parser.add_argument("--sonic-decoder-path", type=str, default="")
    parser.add_argument("--mimic-lite-onnx-path", type=str, default="")
    parser.add_argument("--mimic-lite-yaml-path", type=str, default="")
    parser.add_argument("--max-episodes", "--limit", dest="max_episodes", type=int, default=0)
    parser.add_argument("--include-pattern", action="append", default=[])
    parser.add_argument("--exclude-pattern", action="append", default=[])
    parser.add_argument("--include-multicam", action="store_true", default=False)
    parser.add_argument("--timeout-seconds", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recording-save-workers", type=int, default=1)
    parser.add_argument("--recording-save-queue-size", type=int, default=4)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--disable-cameras", action="store_true", default=False)
    parser.add_argument("--enable-perspective-camera", action="store_true", default=False)
    parser.add_argument("--disable-front-camera", action="store_true", default=False)
    parser.add_argument("--disable-wrist-cameras", action="store_true", default=False)
    parser.add_argument("--disable-dex3", action="store_true", default=False)
    parser.add_argument("--stop-on-error", action="store_true", default=False)
    parser.add_argument("--overwrite", "--force", dest="overwrite", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    parser.add_argument("--image-port-base", type=int, default=5555)
    parser.add_argument("--image-port-stride", type=int, default=10)
    parser.add_argument("--image-xrobot-port-base", type=int, default=DEFAULT_IMAGE_XROBOT_PORT_BASE)
    parser.add_argument("--image-xrobot-port-stride", type=int, default=10)
    parser.add_argument("--image-redis-key-prefix", type=str, default=DEFAULT_IMAGE_REDIS_KEY_PREFIX)
    parser.add_argument("--image-dds-topic", type=str, default=DEFAULT_IMAGE_DDS_TOPIC)
    parser.add_argument("--shm-prefix", type=str, default=DEFAULT_SHM_PREFIX)
    parser.add_argument("--extra-sim-arg", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.parallel_jobs <= 0:
        raise SystemExit("--parallel-jobs must be >= 1")
    if args.enable_perspective_camera and args.disable_cameras:
        raise SystemExit(
            "--enable-perspective-camera requires camera rendering; remove --disable-cameras"
        )

    jobs = discover_jobs(
        args.source_roots,
        backend=args.backend,
        output_root_override=args.output_root,
        output_suffix=args.output_suffix,
        env_config_yaml=args.env_config_yaml,
        include_patterns=args.include_pattern,
        exclude_patterns=args.exclude_pattern,
        exclude_multicam=not args.include_multicam,
        overwrite=bool(args.overwrite),
        limit=int(args.max_episodes),
    )
    if not jobs:
        print("No recordings matched the rerecord criteria.")
        return 0

    require_onnx = False if args.dry_run else any(BACKENDS[j.backend].requires_onnx for j in jobs)
    python_bin = (
        args.python_bin
        if (args.dry_run and args.python_bin != "auto")
        else resolve_python_bin(args.python_bin, require_onnx=require_onnx)
    )
    robot_usd_override = resolve_robot_usd_override(
        collider_mode=args.robot_collider_mode,
        explicit=args.robot_usd_override,
    )
    base_env = build_subprocess_env(
        robot_usd_override,
        enable_perspective_camera=bool(args.enable_perspective_camera),
    )
    config = BatchConfig(
        python_bin=python_bin,
        base_env=base_env,
        replay_mode=args.replay_mode,
        device=args.device,
        robot_type=args.robot_type,
        robot_usd_override=robot_usd_override,
        task_runtime_profile=args.task_runtime_profile,
        recording_save_workers=args.recording_save_workers,
        recording_save_queue_size=args.recording_save_queue_size,
        seed=args.seed,
        timeout_seconds=args.timeout_seconds,
        parallel_jobs=args.parallel_jobs,
        disable_cameras=bool(args.disable_cameras),
        disable_front_camera=bool(args.disable_front_camera),
        disable_wrist_cameras=bool(args.disable_wrist_cameras),
        enable_perspective_camera=bool(args.enable_perspective_camera),
        disable_dex3=bool(args.disable_dex3),
        headless=bool(args.headless),
        stop_on_error=bool(args.stop_on_error),
        dry_run=bool(args.dry_run),
        image_port_base=args.image_port_base,
        image_port_stride=args.image_port_stride,
        image_xrobot_port_base=args.image_xrobot_port_base,
        image_xrobot_port_stride=args.image_xrobot_port_stride,
        image_redis_key_prefix=args.image_redis_key_prefix,
        image_dds_topic=args.image_dds_topic,
        shm_prefix=args.shm_prefix,
        sonic_encoder_path=args.sonic_encoder_path,
        sonic_decoder_path=args.sonic_decoder_path,
        mimic_lite_onnx_path=args.mimic_lite_onnx_path,
        mimic_lite_yaml_path=args.mimic_lite_yaml_path,
        extra_sim_args=tuple(args.extra_sim_arg),
    )
    return run_rerecord_batch(jobs, config)
