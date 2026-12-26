"""Worker runtime isolation, command construction, and safe subprocess execution."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Sequence, TypeVar

import numpy as np

from .registry import ISAACLAB_ROOT


DEFAULT_IMAGE_REDIS_KEY_PREFIX = "isaac_image"
DEFAULT_IMAGE_DDS_TOPIC = "rt/isaac_image"
DEFAULT_IMAGE_XROBOT_PORT_BASE = 12345
DEFAULT_SHM_PREFIX = "isaac_multi_image_shm"
SHM_NAME_ENV_VAR = "ISAAC_IMAGE_SHM_NAME"
SIM_MAIN = ISAACLAB_ROOT / "sim_main.py"
PERSPECTIVE_RERECORD_SHM_SIZE_BYTES = 64 * 1024 * 1024

DEFAULT_BOX_ROBOT_USD = (
    ISAACLAB_ROOT
    / "assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0_m2.usd"
).resolve()
DEFAULT_FOURPOINTS_ROBOT_USD = (
    ISAACLAB_ROOT
    / "assets/robots/g1-29dof_wholebody_dex3/temp/g1_29dof_with_dex3_rev_1_0_fourpoints.usd"
).resolve()

T = TypeVar("T")


@dataclass(frozen=True)
class WorkerRuntimeConfig:
    worker_index: int
    runtime_tag: str
    shm_name: str
    image_zmq_port: int
    world_camera_port: int
    left_wrist_camera_port: int
    right_wrist_camera_port: int
    image_xrobot_port: int
    image_redis_key_prefix: str
    image_dds_topic: str


def build_worker_runtime_config(
    *,
    worker_index: int,
    image_port_base: int,
    image_port_stride: int,
    image_xrobot_port_base: int = DEFAULT_IMAGE_XROBOT_PORT_BASE,
    image_xrobot_port_stride: int = 10,
    shm_prefix: str = DEFAULT_SHM_PREFIX,
    image_redis_key_prefix: str = DEFAULT_IMAGE_REDIS_KEY_PREFIX,
    image_dds_topic: str = DEFAULT_IMAGE_DDS_TOPIC,
    process_id: int | None = None,
    session_token: str | None = None,
) -> WorkerRuntimeConfig:
    process_id = os.getpid() if process_id is None else int(process_id)
    token = session_token or secrets.token_hex(4)
    port_base = int(image_port_base) + int(worker_index) * int(image_port_stride)
    xrobot_port = int(image_xrobot_port_base) + int(worker_index) * int(image_xrobot_port_stride)
    runtime_tag = f"w{int(worker_index):02d}_p{process_id}_{token}"
    shm_base = shm_prefix or DEFAULT_SHM_PREFIX
    redis_base = image_redis_key_prefix or DEFAULT_IMAGE_REDIS_KEY_PREFIX
    dds_base = image_dds_topic or DEFAULT_IMAGE_DDS_TOPIC
    return WorkerRuntimeConfig(
        worker_index=int(worker_index),
        runtime_tag=runtime_tag,
        shm_name=f"{shm_base}_{runtime_tag}",
        image_zmq_port=port_base,
        world_camera_port=port_base + 1,
        left_wrist_camera_port=port_base + 2,
        right_wrist_camera_port=port_base + 3,
        image_xrobot_port=xrobot_port,
        image_redis_key_prefix=f"{redis_base}_{runtime_tag}",
        image_dds_topic=f"{dds_base}_{runtime_tag}",
    )


def build_worker_env(
    base_env: dict[str, str],
    runtime_config: WorkerRuntimeConfig,
) -> dict[str, str]:
    env = dict(base_env)
    env[SHM_NAME_ENV_VAR] = runtime_config.shm_name
    return env


def append_image_runtime_args(
    command: list[str],
    runtime_config: WorkerRuntimeConfig,
) -> list[str]:
    command.extend(
        [
            "--image_zmq_port",
            str(runtime_config.image_zmq_port),
            "--world_camera_port",
            str(runtime_config.world_camera_port),
            "--left_wrist_camera_port",
            str(runtime_config.left_wrist_camera_port),
            "--right_wrist_camera_port",
            str(runtime_config.right_wrist_camera_port),
            "--image_xrobot_port",
            str(runtime_config.image_xrobot_port),
            "--image_redis_key_prefix",
            runtime_config.image_redis_key_prefix,
            "--image_dds_topic",
            runtime_config.image_dds_topic,
        ]
    )
    return command


def chunk_round_robin(items: Sequence[T], chunk_count: int) -> list[list[T]]:
    chunk_count = max(1, int(chunk_count))
    chunks: list[list[T]] = [[] for _ in range(chunk_count)]
    for index, item in enumerate(items):
        chunks[index % chunk_count].append(item)
    return chunks


def allocate_job_output_dir(output_root: Path, source_stem: str, runtime_tag: str) -> Path:
    safe_stem = source_stem.replace(os.sep, "_")
    return (output_root / ".tmp_rerecord" / f"{safe_stem}_{runtime_tag}").resolve()


def move_tree_contents(src_dir: Path, dst_dir: Path) -> None:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        destination = dst_dir / child.name
        if child.is_dir():
            move_tree_contents(child, destination)
            child.rmdir()
            continue
        if destination.exists():
            raise FileExistsError(f"Destination already exists: {destination}")
        shutil.move(str(child), str(destination))


def remove_dir_if_empty(path: Path, stop_at: Path | None = None) -> None:
    current = path.resolve()
    stop_resolved = stop_at.resolve() if stop_at is not None else None
    while current.exists():
        if stop_resolved is not None and current == stop_resolved:
            break
        try:
            current.rmdir()
        except OSError:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent


def reset_text_log(path: Path, header_lines: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in header_lines or ():
            handle.write(str(line).rstrip("\n"))
            handle.write("\n")


def append_text_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        if text and not text.endswith("\n"):
            handle.write("\n")


def format_rerecord_summary_entry(
    *,
    index: int,
    total_jobs: int,
    source_file: Path | str,
    output_dir: Path | str,
    log_path: Path | str,
    status: str,
    rerecorded_npz: Path | str | None = None,
    final_reward: float | None = None,
    max_reward: float | None = None,
    any_success: bool | None = None,
    return_code: int | None = None,
) -> str:
    lines = [
        f"[{int(index)}/{int(total_jobs)}] rerecording {source_file}",
        f"  output_dir={output_dir}",
        f"  log={log_path}",
    ]
    if status == "success":
        effective_max_reward = max_reward if max_reward is not None else final_reward
        effective_any_success = any_success
        if effective_any_success is None and effective_max_reward is not None:
            effective_any_success = bool(float(effective_max_reward) > 1e-6)

        final_text = f"{float(final_reward):.4f}" if final_reward is not None else "<missing>"
        max_text = (
            f"{float(effective_max_reward):.4f}"
            if effective_max_reward is not None
            else "<missing>"
        )
        any_text = (
            str(bool(effective_any_success)).lower()
            if effective_any_success is not None
            else "<missing>"
        )
        lines.append(
            f"  success -> {rerecorded_npz}"
            f" final_reward={final_text}"
            f" max_reward={max_text}"
            f" any_success={any_text}"
        )
    else:
        failure_line = f"  {status}"
        if return_code is not None:
            failure_line += f" return_code={int(return_code)}"
        if rerecorded_npz:
            failure_line += f" output={rerecorded_npz}"
        lines.append(failure_line)
    return "\n".join(lines) + "\n"


def resolve_python_bin(requested: str, *, require_onnx: bool = False) -> str:
    """Resolve the simulation Python binary from CLI flag, env var, or current interpreter."""
    if requested and requested != "auto":
        return requested
    env_py = os.environ.get("UNITREE_SIM_PYTHON", "").strip()
    candidates: list[str] = []
    if env_py:
        candidates.append(env_py)
    candidates.append(sys.executable)
    if not require_onnx:
        return candidates[0]
    for candidate in candidates:
        if not Path(candidate).exists():
            continue
        result = subprocess.run(
            [candidate, "-c", "import onnxruntime"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return candidate
    raise SystemExit(
        "No usable python interpreter with onnxruntime was found. "
        "Pass --python-bin or set UNITREE_SIM_PYTHON."
    )


def resolve_robot_usd_override(*, collider_mode: str = "box", explicit: str = "") -> str:
    if explicit:
        robot_usd = Path(explicit).expanduser().resolve()
        if not robot_usd.is_file():
            raise SystemExit(f"ROBOT_USD_OVERRIDE not found: {robot_usd}")
        return str(robot_usd)
    if collider_mode == "box":
        return str(DEFAULT_BOX_ROBOT_USD) if DEFAULT_BOX_ROBOT_USD.is_file() else ""
    if collider_mode == "fourpoints":
        return str(DEFAULT_FOURPOINTS_ROBOT_USD) if DEFAULT_FOURPOINTS_ROBOT_USD.is_file() else ""
    return ""


def build_subprocess_env(
    robot_usd_override: str | None,
    *,
    enable_perspective_camera: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PROJECT_ROOT", str(ISAACLAB_ROOT))
    pythonpath_parts = [part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]
    isaaclab_root_str = str(ISAACLAB_ROOT)
    if isaaclab_root_str not in pythonpath_parts:
        pythonpath_parts.insert(0, isaaclab_root_str)
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    if robot_usd_override:
        env["ROBOT_USD_OVERRIDE"] = robot_usd_override
    else:
        env.pop("ROBOT_USD_OVERRIDE", None)
    if enable_perspective_camera:
        env.setdefault("ISAAC_IMAGE_SHM_SIZE_BYTES", str(PERSPECTIVE_RERECORD_SHM_SIZE_BYTES))
    return env


def build_sim_command(
    *,
    python_bin: str,
    gmt_backend: str,
    replay_file: Path,
    output_dir: Path,
    task_name: str,
    env_config_yaml: Path | str,
    runtime_config: WorkerRuntimeConfig,
    replay_mode: str,
    device: str = "cpu",
    robot_type: str = "g129",
    task_runtime_profile: str = "auto",
    recording_save_workers: int = 1,
    recording_save_queue_size: int = 4,
    seed: int = 42,
    disable_cameras: bool = False,
    disable_front_camera: bool = False,
    disable_wrist_cameras: bool = False,
    enable_perspective_camera: bool = False,
    disable_dex3: bool = False,
    headless: bool = True,
    extra_backend_args: Sequence[str] = (),
    extra_sim_args: Sequence[str] = (),
) -> list[str]:
    command = [
        python_bin,
        "-u",
        str(SIM_MAIN),
        "--device",
        device,
        "--env_config_yaml",
        str(env_config_yaml),
        "--task",
        str(task_name),
        "--robot_type",
        robot_type,
        "--input_source",
        "replay",
        "--gmt_backend",
        gmt_backend,
    ]
    command.extend(extra_backend_args)
    command.extend(
        [
            "--replay_file",
            str(replay_file),
            "--replay_mode",
            replay_mode,
            "--task_runtime_profile",
            task_runtime_profile,
            "--record_during_replay",
            "--exit_when_replay_complete",
            "--recording_save_dir",
            str(output_dir),
            "--recording_save_workers",
            str(recording_save_workers),
            "--recording_save_queue_size",
            str(recording_save_queue_size),
            "--seed",
            str(seed),
        ]
    )
    append_image_runtime_args(command, runtime_config)
    if not disable_cameras:
        command.append("--enable_cameras")
        if disable_front_camera:
            command.append("--disable_front_camera")
        if disable_wrist_cameras:
            command.append("--disable_wrist_cameras")
        else:
            command.append("--enable_wrist_cameras")
        if enable_perspective_camera:
            command.append("--enable_perspective_camera")
    if not disable_dex3:
        command.append("--enable_dex3_dds")
    if headless:
        command.append("--headless")
    command.extend(extra_sim_args)
    return command


def _is_finished_npz(path: Path) -> bool:
    return path.suffix == ".npz" and not path.stem.endswith("_temp")


def find_new_npz_files(output_dir: Path, before_files: set[Path]) -> list[Path]:
    after_files = {
        path.resolve() for path in output_dir.glob("*.npz") if _is_finished_npz(path)
    }
    return sorted(after_files - before_files, key=lambda path: path.stat().st_mtime)


def wait_until_npz_readable(
    path: Path,
    timeout_s: float = 120.0,
    interval_s: float = 0.5,
) -> None:
    deadline = time.time() + timeout_s
    last_exc = None
    while time.time() < deadline:
        try:
            with np.load(path, allow_pickle=True) as data:
                _ = data.files
            return
        except Exception as exc:
            last_exc = exc
            time.sleep(interval_s)
    raise RuntimeError(f"npz never became readable: {path} ({last_exc})")


def read_rerecord_metrics(path: Path) -> tuple[float | None, float | None, bool | None]:
    with np.load(path, allow_pickle=True) as data:
        def _read_float(key: str) -> float | None:
            if key not in data:
                return None
            value = np.asarray(data[key], dtype=np.float32).reshape(-1)
            return None if value.size == 0 else float(value[0])

        def _read_bool(key: str) -> bool | None:
            if key not in data:
                return None
            value = np.asarray(data[key]).reshape(-1)
            return None if value.size == 0 else bool(value[0])

        final_reward = _read_float("rerecord_final_reward")
        max_reward = _read_float("rerecord_max_reward")
        if max_reward is None:
            max_reward = final_reward
        any_success = _read_bool("rerecord_any_success")
        if any_success is None and max_reward is not None:
            any_success = bool(max_reward > 1e-6)
        return final_reward, max_reward, any_success


def infer_failure_status_from_log(log_path: Path) -> str | None:
    if not log_path.is_file():
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    markers = (
        ("Failed to parse environment configuration", "failed_to_parse_env_config"),
        ("Failed to create environment:", "failed_to_create_environment"),
        ("Failed to create action provider:", "failed_to_create_action_provider"),
        ("Failed to create dds:", "failed_to_create_dds"),
        ("program exception:", "program_exception"),
        ("Failed to create any GPU devices", "failed_to_create_gpu_device"),
        ("no CUDA-capable device is detected", "failed_to_create_cuda_context"),
    )
    for needle, label in markers:
        if needle in text:
            return label
    if (
        "Simulation App Shutting Down" in text
        and "STARTING RECORDING IMMEDIATELY AFTER ENV.RESET()" not in text
    ):
        return "app_shutdown_before_control_loop"
    return None


def wait_for_rerecord_completion(
    *,
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    log_handle: Any,
    output_dir: Path,
    timeout_seconds: float,
) -> tuple[int | None, bool, bool]:
    before_npz = {path.resolve() for path in output_dir.glob("*.npz")}
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    start_time = time.time()
    stable_count = 0
    detected_output = False
    timed_out = False
    last_output_file = ""
    last_size = -1

    while True:
        if process.poll() is not None:
            return process.returncode, bool(find_new_npz_files(output_dir, before_npz)), timed_out

        if timeout_seconds > 0 and time.time() - start_time > timeout_seconds:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            break

        new_npz_files = find_new_npz_files(output_dir, before_npz)
        if new_npz_files:
            latest_output = new_npz_files[-1]
            current_size = latest_output.stat().st_size
            if str(latest_output) == last_output_file and current_size == last_size:
                stable_count += 1
            else:
                stable_count = 0
                last_output_file = str(latest_output)
                last_size = current_size

            if stable_count >= 2:
                detected_output = True
                log_handle.write(f"[watchdog] detected stable rerecord output: {latest_output}\n")
                log_handle.flush()
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                break

        if process.poll() is not None:
            return process.returncode, bool(new_npz_files), timed_out

        time.sleep(1.0)

    try:
        process.wait(timeout=30.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10.0)

    new_npz_files = find_new_npz_files(output_dir, before_npz)
    return process.returncode, bool(new_npz_files), timed_out
