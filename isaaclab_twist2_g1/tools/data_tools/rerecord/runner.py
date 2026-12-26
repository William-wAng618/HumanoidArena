"""Batch execution runner for unified multicam rerecording."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any

from .discovery import RerecordJob, append_manifest, read_npz_meta
from .registry import BACKENDS, ISAACLAB_ROOT, REPO_ROOT
from .worker import (
    DEFAULT_IMAGE_DDS_TOPIC,
    DEFAULT_IMAGE_REDIS_KEY_PREFIX,
    DEFAULT_IMAGE_XROBOT_PORT_BASE,
    DEFAULT_SHM_PREFIX,
    WorkerRuntimeConfig,
    allocate_job_output_dir,
    append_text_log,
    build_sim_command,
    build_worker_env,
    build_worker_runtime_config,
    chunk_round_robin,
    find_new_npz_files,
    format_rerecord_summary_entry,
    infer_failure_status_from_log,
    move_tree_contents,
    read_rerecord_metrics,
    remove_dir_if_empty,
    reset_text_log,
    wait_for_rerecord_completion,
    wait_until_npz_readable,
)


DEFAULT_MIMIC_LITE_ONNX_PATH = (
    ISAACLAB_ROOT / "assets/checkpoints/mimic_lite/policy-xua2csee-4000.onnx"
).resolve()
DEFAULT_MIMIC_LITE_YAML_PATH = (
    ISAACLAB_ROOT / "assets/checkpoints/mimic_lite/policy-xua2csee-4000.yaml"
).resolve()


@dataclass
class BatchConfig:
    python_bin: str
    base_env: dict[str, str]
    replay_mode: str = ""
    device: str = "cpu"
    robot_type: str = "g129"
    robot_usd_override: str = ""
    task_runtime_profile: str = "auto"
    recording_save_workers: int = 1
    recording_save_queue_size: int = 4
    seed: int = 42
    timeout_seconds: float = 0.0
    parallel_jobs: int = 4
    disable_cameras: bool = False
    disable_front_camera: bool = False
    disable_wrist_cameras: bool = False
    enable_perspective_camera: bool = False
    disable_dex3: bool = False
    headless: bool = True
    stop_on_error: bool = False
    dry_run: bool = False
    image_port_base: int = 5555
    image_port_stride: int = 10
    image_xrobot_port_base: int = DEFAULT_IMAGE_XROBOT_PORT_BASE
    image_xrobot_port_stride: int = 10
    image_redis_key_prefix: str = DEFAULT_IMAGE_REDIS_KEY_PREFIX
    image_dds_topic: str = DEFAULT_IMAGE_DDS_TOPIC
    shm_prefix: str = DEFAULT_SHM_PREFIX
    sonic_encoder_path: str = ""
    sonic_decoder_path: str = ""
    mimic_lite_onnx_path: str = ""
    mimic_lite_yaml_path: str = ""
    extra_sim_args: tuple[str, ...] = field(default_factory=tuple)


def backend_extra_args(backend: str, config: BatchConfig) -> list[str]:
    if backend == "sonic":
        args: list[str] = []
        enc = config.sonic_encoder_path or os.environ.get("SONIC_ENCODER_PATH", "")
        dec = config.sonic_decoder_path or os.environ.get("SONIC_DECODER_PATH", "")
        if enc:
            args.extend(["--sonic_encoder_path", enc])
        if dec:
            args.extend(["--sonic_decoder_path", dec])
        return args
    if backend == "mimic_lite":
        onnx = config.mimic_lite_onnx_path or os.environ.get("MIMIC_LITE_ONNX_PATH", "")
        yaml = config.mimic_lite_yaml_path or os.environ.get("MIMIC_LITE_YAML_PATH", "")
        if not onnx and DEFAULT_MIMIC_LITE_ONNX_PATH.is_file():
            onnx = str(DEFAULT_MIMIC_LITE_ONNX_PATH)
        if not yaml and DEFAULT_MIMIC_LITE_YAML_PATH.is_file():
            yaml = str(DEFAULT_MIMIC_LITE_YAML_PATH)
        args = []
        if onnx:
            args.extend(["--mimic_lite_onnx_path", onnx])
        if yaml:
            args.extend(["--mimic_lite_yaml_path", yaml])
        return args
    return []


def build_job_command(
    job: RerecordJob,
    output_dir: Path,
    config: BatchConfig,
    runtime_config: WorkerRuntimeConfig,
) -> list[str]:
    spec = BACKENDS[job.backend]
    replay_mode = config.replay_mode or spec.default_replay_mode
    return build_sim_command(
        python_bin=config.python_bin,
        gmt_backend=spec.gmt_backend,
        replay_file=job.source_file,
        output_dir=output_dir,
        task_name=job.task_name,
        env_config_yaml=job.env_config,
        runtime_config=runtime_config,
        replay_mode=replay_mode,
        device=config.device,
        robot_type=config.robot_type,
        task_runtime_profile=config.task_runtime_profile,
        recording_save_workers=config.recording_save_workers,
        recording_save_queue_size=config.recording_save_queue_size,
        seed=config.seed,
        disable_cameras=config.disable_cameras,
        disable_front_camera=config.disable_front_camera,
        disable_wrist_cameras=config.disable_wrist_cameras,
        enable_perspective_camera=config.enable_perspective_camera,
        disable_dex3=config.disable_dex3,
        headless=config.headless,
        extra_backend_args=backend_extra_args(job.backend, config),
        extra_sim_args=config.extra_sim_args,
    )


def _log_runtime_details(log_handle: Any, runtime_config: WorkerRuntimeConfig) -> None:
    log_handle.write(f"RUNTIME_TAG: {runtime_config.runtime_tag}\n")
    log_handle.write(f"SHM_NAME: {runtime_config.shm_name}\n")
    log_handle.write(
        "IMAGE_PORTS: "
        f"front={runtime_config.image_zmq_port} "
        f"world={runtime_config.world_camera_port} "
        f"left={runtime_config.left_wrist_camera_port} "
        f"right={runtime_config.right_wrist_camera_port} "
        f"xrobot={runtime_config.image_xrobot_port}\n"
    )
    log_handle.write(f"IMAGE_REDIS_KEY_PREFIX: {runtime_config.image_redis_key_prefix}\n")
    log_handle.write(f"IMAGE_DDS_TOPIC: {runtime_config.image_dds_topic}\n")


def execute_rerecord_job(
    *,
    job: RerecordJob,
    total_jobs: int,
    config: BatchConfig,
    runtime_config: WorkerRuntimeConfig,
    print_lock: threading.Lock,
    manifest_lock: threading.Lock,
    summary_lock: threading.Lock,
) -> dict[str, Any]:
    spec = BACKENDS[job.backend]
    temp_output_dir = allocate_job_output_dir(
        job.output_root, job.source_file.stem, runtime_config.runtime_tag
    )
    command = build_job_command(job, temp_output_dir, config, runtime_config)
    log_dir = job.output_root / "rerecord_logs"
    log_path = log_dir / f"{job.source_file.stem}.log"

    with print_lock:
        print(f"[{job.index}/{total_jobs}] ({job.backend}) rerecording {job.source_file}")
        print(f"  output_dir={job.output_dir}")
        print(f"  temp_output_dir={temp_output_dir}")
        print(f"  log={log_path}")
        print(
            f"  runtime={runtime_config.runtime_tag} "
            f"ports={runtime_config.image_zmq_port}/{runtime_config.world_camera_port}/"
            f"{runtime_config.left_wrist_camera_port}/{runtime_config.right_wrist_camera_port}"
        )
        print(f"  shm={runtime_config.shm_name}")

    if config.dry_run:
        with print_lock:
            print("  command=" + " ".join(command))
        return {"status": "dry_run", "source_file": job.source_file, "backend": job.backend}

    job.output_dir.mkdir(parents=True, exist_ok=True)
    temp_output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    before_npz = {path.resolve() for path in temp_output_dir.glob("*.npz")}
    started_at = time.time()

    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write("COMMAND: " + " ".join(command) + "\n")
        log_handle.write(f"BACKEND: {job.backend}\n")
        log_handle.write(
            f"ROBOT_USD_OVERRIDE: {config.base_env.get('ROBOT_USD_OVERRIDE', '<default>')}\n"
        )
        _log_runtime_details(log_handle, runtime_config)
        log_handle.flush()
        return_code, detected_output, timed_out = wait_for_rerecord_completion(
            command=command,
            cwd=REPO_ROOT,
            env=build_worker_env(config.base_env, runtime_config),
            log_handle=log_handle,
            output_dir=temp_output_dir,
            timeout_seconds=config.timeout_seconds,
        )
    elapsed = time.time() - started_at

    new_npz_files = find_new_npz_files(temp_output_dir, before_npz)
    rerecorded_tmp_npz = new_npz_files[-1] if new_npz_files else None

    rerecorded_schema = ""
    final_reward = None
    max_reward = None
    any_success = None
    unreadable_error = None
    if rerecorded_tmp_npz is not None:
        try:
            wait_until_npz_readable(rerecorded_tmp_npz)
            rerecorded_schema, _ = read_npz_meta(rerecorded_tmp_npz)
            final_reward, max_reward, any_success = read_rerecord_metrics(rerecorded_tmp_npz)
            if (
                final_reward is None
                and max_reward is None
                and spec.fallback_metrics_from_log is not None
            ):
                final_reward, max_reward, any_success = spec.fallback_metrics_from_log(log_path)
        except Exception as exc:
            unreadable_error = str(exc)

    status = "success"
    if timed_out:
        status = "timeout"
    elif (
        spec.check_return_code_on_success
        and return_code not in {0, 130, -2, 143, -15}
        and not detected_output
    ):
        status = "failed"
    elif rerecorded_tmp_npz is None:
        status = "missing_output"
    elif unreadable_error is not None:
        status = "invalid_output"
    elif spec.output_schemas is not None and rerecorded_schema not in spec.output_schemas:
        status = f"unexpected_schema:{rerecorded_schema or 'missing'}"
    elif detected_output and return_code in {130, -2, 143, -15}:
        status = "success"

    if status in {"failed", "missing_output"}:
        inferred = infer_failure_status_from_log(log_path)
        if inferred:
            status = inferred

    rerecorded_npz = None
    if status == "success" and rerecorded_tmp_npz is not None:
        move_tree_contents(temp_output_dir, job.output_dir)
        remove_dir_if_empty(temp_output_dir, job.output_root / ".tmp_rerecord")
        rerecorded_npz = (job.output_dir / rerecorded_tmp_npz.name).resolve()

    payload: dict[str, object] = {
        "backend": job.backend,
        "duration_sec": round(elapsed, 3),
        "env_config": str(job.env_config),
        "log_path": str(log_path.resolve()),
        "rerecorded_npz": str(rerecorded_npz) if rerecorded_npz is not None else "",
        "return_code": return_code,
        "rerecord_final_reward": final_reward,
        "rerecord_max_reward": max_reward,
        "rerecord_any_success": any_success,
        "source": str(job.source_file),
        "status": status,
        "task_name": job.task_name,
        "timestamp": int(time.time()),
    }
    if unreadable_error is not None:
        payload["error"] = unreadable_error

    with manifest_lock:
        append_manifest(job.manifest_path, payload)

    with summary_lock:
        append_text_log(
            job.summary_path,
            format_rerecord_summary_entry(
                index=job.index,
                total_jobs=total_jobs,
                source_file=job.source_file,
                output_dir=job.output_dir,
                log_path=log_path,
                status=status,
                rerecorded_npz=rerecorded_npz,
                final_reward=final_reward,
                max_reward=max_reward,
                any_success=any_success,
                return_code=return_code,
            ),
        )

    with print_lock:
        if status == "success":
            prefix = f"  ok elapsed={elapsed:.1f}s -> " if spec.print_ok_elapsed else "  success -> "
            if final_reward is None and max_reward is None:
                print(f"{prefix}{rerecorded_npz}")
            else:
                final_text = "<missing>" if final_reward is None else f"{final_reward:.4f}"
                max_text = "<missing>" if max_reward is None else f"{max_reward:.4f}"
                any_text = "<missing>" if any_success is None else str(bool(any_success)).lower()
                print(
                    f"{prefix}{rerecorded_npz}"
                    f" final_reward={final_text}"
                    f" max_reward={max_text}"
                    f" any_success={any_text}"
                )
        elif status == "timeout":
            print(f"  FAILED timeout elapsed={elapsed:.1f}s")
        else:
            print(
                f"  FAILED {status} return_code={return_code} "
                f"elapsed={elapsed:.1f}s temp_output_dir={temp_output_dir}"
            )
    return payload


def run_rerecord_batch(jobs: list[RerecordJob], config: BatchConfig) -> int:
    """Execute a batch of ``RerecordJob`` instances across parallel isolated workers."""
    if not jobs:
        print("No recordings matched the rerecord criteria.")
        return 0

    for index, job in enumerate(jobs, start=1):
        job.index = index

    worker_count = min(max(1, config.parallel_jobs), len(jobs))
    if not config.dry_run:
        for summary_path in sorted({job.summary_path.resolve() for job in jobs}):
            reset_text_log(summary_path)

    worker_configs = [
        build_worker_runtime_config(
            worker_index=worker_index,
            image_port_base=config.image_port_base,
            image_port_stride=config.image_port_stride,
            image_xrobot_port_base=config.image_xrobot_port_base,
            image_xrobot_port_stride=config.image_xrobot_port_stride,
            shm_prefix=config.shm_prefix,
            image_redis_key_prefix=config.image_redis_key_prefix,
            image_dds_topic=config.image_dds_topic,
        )
        for worker_index in range(worker_count)
    ]
    job_chunks = chunk_round_robin(jobs, worker_count)

    print(f"python_bin={config.python_bin}")
    print(f"robot_usd_override={config.robot_usd_override or '<default>'}")
    print(f"jobs={len(jobs)}")
    print(f"parallel_jobs={worker_count}")

    print_lock = threading.Lock()
    manifest_lock = threading.Lock()
    summary_lock = threading.Lock()
    stop_event = threading.Event()
    results: list[dict[str, Any]] = []

    def _worker_loop(
        chunk: list[RerecordJob],
        runtime_config: WorkerRuntimeConfig,
    ) -> list[dict[str, Any]]:
        chunk_results: list[dict[str, Any]] = []
        for job in chunk:
            if stop_event.is_set():
                break
            res = execute_rerecord_job(
                job=job,
                total_jobs=len(jobs),
                config=config,
                runtime_config=runtime_config,
                print_lock=print_lock,
                manifest_lock=manifest_lock,
                summary_lock=summary_lock,
            )
            chunk_results.append(res)
            if config.stop_on_error and res["status"] not in {"success", "dry_run"}:
                stop_event.set()
                break
        return chunk_results

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(_worker_loop, chunk, runtime_config)
            for chunk, runtime_config in zip(job_chunks, worker_configs)
            if chunk
        ]
        for future in futures:
            results.extend(future.result())

    success_count = sum(1 for result in results if result["status"] == "success")
    failure_count = sum(
        1 for result in results if result["status"] not in {"success", "dry_run"}
    )
    print(f"done: success={success_count} failure={failure_count}")
    return 0 if failure_count == 0 else 1
