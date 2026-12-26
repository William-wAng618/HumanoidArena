"""Unified multicam rerecord engine for SONIC, TWIST2, and MimicLite."""

from .cli import build_parser, main
from .discovery import MANIFEST_FILENAME, RerecordJob, discover_jobs, read_npz_meta
from .registry import (
    BACKENDS,
    BackendSpec,
    TASK_ENV_STEMS,
    detect_backend_from_npz,
    detect_backend_from_schema,
    resolve_env_config,
)
from .runner import BatchConfig, execute_rerecord_job, run_rerecord_batch
from .worker import (
    WorkerRuntimeConfig,
    append_image_runtime_args,
    build_sim_command,
    build_worker_env,
    build_worker_runtime_config,
    chunk_round_robin,
    format_rerecord_summary_entry,
    move_tree_contents,
)

__all__ = [
    "BACKENDS",
    "BackendSpec",
    "BatchConfig",
    "MANIFEST_FILENAME",
    "RerecordJob",
    "TASK_ENV_STEMS",
    "WorkerRuntimeConfig",
    "append_image_runtime_args",
    "build_parser",
    "build_sim_command",
    "build_worker_env",
    "build_worker_runtime_config",
    "chunk_round_robin",
    "detect_backend_from_npz",
    "detect_backend_from_schema",
    "discover_jobs",
    "execute_rerecord_job",
    "format_rerecord_summary_entry",
    "main",
    "move_tree_contents",
    "read_npz_meta",
    "resolve_env_config",
    "run_rerecord_batch",
]
