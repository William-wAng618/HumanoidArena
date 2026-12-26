"""Declarative backend registry and task-to-env-config resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
ISAACLAB_ROOT = REPO_ROOT / "isaaclab_twist2_g1"
DEFAULT_CONFIG_DIR = (ISAACLAB_ROOT / "tasks/common_env_config").resolve()

MIMIC_LITE_FINAL_REWARD_RE = re.compile(
    r"\[MimicLite\] Final rerecord reward=(?P<reward>-?\d+(?:\.\d+)?)"
)
MIMIC_LITE_MAX_REWARD_RE = re.compile(
    r"\[MimicLite\] Max rerecord reward=(?P<reward>-?\d+(?:\.\d+)?) "
    r"any_success=(?P<success>true|false)"
)


def _read_mimic_lite_metrics_from_log(
    log_path: Path,
) -> tuple[float | None, float | None, bool | None]:
    if not log_path.is_file():
        return None, None, None
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, None, None

    final_reward = None
    for match in MIMIC_LITE_FINAL_REWARD_RE.finditer(text):
        final_reward = float(match.group("reward"))

    max_reward = None
    any_success = None
    for match in MIMIC_LITE_MAX_REWARD_RE.finditer(text):
        max_reward = float(match.group("reward"))
        any_success = match.group("success") == "true"

    if max_reward is None:
        max_reward = final_reward
    if any_success is None and max_reward is not None:
        any_success = bool(max_reward > 1e-6)
    return final_reward, max_reward, any_success


@dataclass(frozen=True)
class BackendSpec:
    name: str
    gmt_backend: str
    env_config_family: str
    default_replay_mode: str
    source_schemas: frozenset[str]
    output_schemas: frozenset[str] | None
    default_output_suffix: str = "_multicam_rerecord"
    requires_onnx: bool = True
    check_return_code_on_success: bool = False
    print_ok_elapsed: bool = False
    fallback_metrics_from_log: Callable[[Path], tuple[float | None, float | None, bool | None]] | None = None


BACKENDS: dict[str, BackendSpec] = {
    "sonic": BackendSpec(
        name="sonic",
        gmt_backend="sonic",
        env_config_family="sonic",
        default_replay_mode="direct_replay",
        source_schemas=frozenset(
            {"sonic_episode_v2", "sonic_episode_v3", "sonic_episode_v4_multicam"}
        ),
        output_schemas=frozenset({"sonic_episode_v3", "sonic_episode_v4_multicam"}),
        requires_onnx=True,
    ),
    "twist2": BackendSpec(
        name="twist2",
        gmt_backend="twist2",
        env_config_family="twist2",
        default_replay_mode="direct",
        source_schemas=frozenset(
            {"twist2_episode_v1", "twist2_episode_v2", "twist2_episode_v3_multicam"}
        ),
        output_schemas=None,
        requires_onnx=False,
        check_return_code_on_success=True,
        print_ok_elapsed=True,
    ),
    "mimic_lite": BackendSpec(
        name="mimic_lite",
        gmt_backend="mimic_lite",
        env_config_family="sonic",
        default_replay_mode="direct_replay",
        source_schemas=frozenset(
            {"mimic_lite_episode_v1", "mimic_lite_episode_v2_multicam"}
        ),
        output_schemas=frozenset(
            {"mimic_lite_episode_v1", "mimic_lite_episode_v2_multicam"}
        ),
        requires_onnx=True,
        fallback_metrics_from_log=_read_mimic_lite_metrics_from_log,
    ),
}

# Single source of truth replacing 3 duplicated TASK_TO_ENV_CONFIG tables.
TASK_ENV_STEMS: dict[str, str] = {
    "Isaac-Move-SmallWarehouse-VisionNavigation-G129-Dex3-Wholebody": (
        "small_warehouse_vision_navigation"
    ),
    "Isaac-Move-Football-Single-G129-Dex3-Wholebody": "football_single",
    "Isaac-Move-PickPlace-Box-G129-Dex3-Wholebody": "pickplace_box",
    "Isaac-Move-Open-Door-G129-Dex3-Wholebody": "opendoor",
    "Isaac-Move-Sit-Sofa-G129-Dex3-Wholebody": "livingroom_sitsofa",
    "Isaac-Move-Boxing-Bag-G129-Dex3-Wholebody": "boxing_bag",
    "Isaac-Move-PickPlace-DoubleDesk-G129-Dex3-Wholebody": "doubledesk",
}


def resolve_env_config(
    task_name: str,
    backend: str,
    *,
    config_dir: Path | None = None,
    explicit_yaml: str = "",
) -> Path:
    """Resolve the common_env_config YAML path for a ``(task_name, backend)`` pair."""
    if explicit_yaml:
        return Path(explicit_yaml).expanduser().resolve()

    spec = BACKENDS[backend]
    base_dir = (config_dir or DEFAULT_CONFIG_DIR).resolve()
    stem = TASK_ENV_STEMS.get(task_name)
    if stem is not None:
        candidate = (base_dir / f"{stem}_{spec.env_config_family}.yaml").resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Env config not found for task='{task_name}', backend='{backend}': {candidate}"
        )

    # Convention fallback for future tasks named Isaac-Move-<Name>-G129-...
    slug = (
        task_name.replace("Isaac-Move-", "")
        .replace("-G129-Dex3-Wholebody", "")
        .replace("-", "_")
        .lower()
    )
    candidate = (base_dir / f"{slug}_{spec.env_config_family}.yaml").resolve()
    if candidate.is_file():
        return candidate
    raise KeyError(
        f"No env_config mapping configured for task='{task_name}', backend='{backend}' "
        f"(tried {candidate})"
    )


def detect_backend_from_schema(schema_version: str) -> str | None:
    """Infer backend name from an episode ``schema_version`` string."""
    schema = str(schema_version or "").strip().lower()
    if schema.startswith("sonic_episode_"):
        return "sonic"
    if schema.startswith("twist2_episode_"):
        return "twist2"
    if schema.startswith("mimic_lite_episode_"):
        return "mimic_lite"
    return None


def detect_backend_from_npz(npz_path: Path) -> str:
    """Infer backend name from an episode NPZ's schema, keys, or path."""
    path = Path(npz_path)
    with np.load(path, allow_pickle=True) as data:
        if "schema_version" in data:
            schema = str(np.asarray(data["schema_version"]).item())
            detected = detect_backend_from_schema(schema)
            if detected is not None:
                return detected
        files = set(data.files)
        if "robot_twist2_inference_qpos" in files or "robot_obs_buf" in files:
            return "twist2"
        if "mimic_policy" in files or "mimic_command" in files:
            return "mimic_lite"
        if "encoder_input" in files or "human_smpl_joints" in files:
            return "sonic"

    parts = {part.lower() for part in path.parts}
    for name in ("sonic", "twist2", "mimic_lite"):
        if name in parts:
            return name
    raise ValueError(f"Could not auto-detect backend for {path}")
