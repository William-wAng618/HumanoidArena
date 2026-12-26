"""Environment construction, camera wiring, and replay initial-state restore."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common_env_objects import (
    apply_deterministic_object_resets_with_seed,
    apply_explicit_env_object_states,
    get_recordable_env_object_specs,
    set_current_episode_object_seed,
)

logger = logging.getLogger(__name__)


def _resolve_wrist_camera_pair(args: argparse.Namespace, env_cfg: Any):
    """Pick wrist camera presets that match the hand variant in use."""
    from tasks.common_config import CameraPresets

    usd_path = ""
    try:
        usd_path = str(env_cfg.scene.robot.spawn.usd_path).lower()
    except Exception:
        usd_path = ""

    if getattr(args, "enable_dex3_dds", False) or "dex3" in usd_path:
        return CameraPresets.left_dex3_wrist_camera(), CameraPresets.right_dex3_wrist_camera(), "dex3"
    if getattr(args, "enable_inspire_dds", False) or "inspire" in usd_path:
        return (
            CameraPresets.left_inspire_wrist_camera(),
            CameraPresets.right_inspire_wrist_camera(),
            "inspire",
        )
    if getattr(args, "enable_dex1_dds", False) or "dex1" in usd_path or "gripper" in usd_path:
        return (
            CameraPresets.left_gripper_wrist_camera(),
            CameraPresets.right_gripper_wrist_camera(),
            "gripper",
        )
    # Most replay/live G1 whole-body tasks in this repo use Dex3 hands.
    return (
        CameraPresets.left_dex3_wrist_camera(),
        CameraPresets.right_dex3_wrist_camera(),
        "dex3(default)",
    )


def _add_world_camera(env_cfg: Any, args: argparse.Namespace) -> None:
    if not getattr(args, "enable_world_camera", False):
        return
    scene_cfg = getattr(env_cfg, "scene", None)
    if scene_cfg is None:
        raise ValueError("PerspectiveCamera requested but env_cfg has no scene config")
    existing = getattr(scene_cfg, "world_camera", None)
    if existing is not None:
        logger.info("World camera kept from scene config: %s", existing.prim_path)
        return
    from tasks.common_config import CameraPresets

    scene_cfg.world_camera = CameraPresets.g1_world_camera()
    logger.info("World camera added from default preset: %s", scene_cfg.world_camera.prim_path)


def _drop_front_camera(env_cfg: Any, args: argparse.Namespace) -> None:
    if not getattr(args, "disable_front_camera", False):
        return
    scene_cfg = getattr(env_cfg, "scene", None)
    if scene_cfg is None:
        raise ValueError("disable_front_camera requested but env_cfg has no scene config")
    if getattr(scene_cfg, "front_camera", None) is None:
        logger.info("Front camera already absent from scene config")
        return
    scene_cfg.front_camera = None
    logger.info("Front camera disabled in scene config")


def _add_wrist_cameras(env_cfg: Any, args: argparse.Namespace) -> None:
    if not getattr(args, "enable_wrist_cameras", False):
        return
    left_cfg, right_cfg, hand_variant = _resolve_wrist_camera_pair(args, env_cfg)
    env_cfg.scene.left_wrist_camera = left_cfg
    env_cfg.scene.right_wrist_camera = right_cfg
    logger.info(
        "Wrist cameras enabled (variant=%s, left=%s, right=%s)",
        hand_variant,
        left_cfg.prim_path,
        right_cfg.prim_path,
    )


def build_env_cfg(args: argparse.Namespace) -> Any:
    """Build the task env config and apply all CLI and YAML overrides."""
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from tasks.common_env_config import apply_env_config_yaml

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.env_name = args.task

    # The world camera must exist before the YAML override runs so a YAML can tune it.
    _add_world_camera(env_cfg, args)
    apply_env_config_yaml(
        env_cfg,
        args.env_config_yaml,
        task_name=args.task,
        route_name=args.gmt_backend or args.action_source,
    )
    _drop_front_camera(env_cfg, args)
    _add_wrist_cameras(env_cfg, args)

    # CLI seed wins over the task default.
    seed_value = args.seed if args.seed is not None else 42
    env_cfg.seed = seed_value
    logger.info("Environment seed set to %d", seed_value)
    return env_cfg


def create_env(args: argparse.Namespace, env_cfg: Any) -> Any:
    """Instantiate the gym environment and attach the runtime attributes used downstream."""
    import gymnasium as gym
    from tools.get_stiffness import get_robot_stiffness_from_env

    env = gym.make(args.task, cfg=env_cfg).unwrapped
    # camera_state.py and the action providers read these attributes.
    env._enable_world_camera_stream = bool(getattr(args, "enable_world_camera", False))
    env._request_main_loop_exit = False
    logger.info("Environment created (robot init_pos=%s)", env.cfg.scene.robot.init_state.pos)
    logger.info("Robot USD: %s", env.cfg.scene.robot.spawn.usd_path)

    try:
        stiffness_data = get_robot_stiffness_from_env(env)
        if stiffness_data:
            logger.info("Robot stiffness/damping read from the runtime environment")
        else:
            logger.warning("Robot stiffness/damping unavailable before reset")
    except Exception as exc:
        logger.warning("Failed to read robot stiffness/damping: %s", exc)
    return env


def initialize_task_scene(env: Any, env_cfg: Any, args: argparse.Namespace) -> None:
    """Run the task-specific scene initialisation hook, if the config defines one."""
    try:
        init_fn = getattr(env_cfg, "initialize_task_scene", None)
        if callable(init_fn):
            init_fn(env, args)
        else:
            from tasks.common_runtime import apply_optional_runtime_augments

            apply_optional_runtime_augments(args)
            legacy_fn = getattr(env_cfg, "apply_runtime_setup", None)
            if callable(legacy_fn):
                legacy_fn(env, args)
    except Exception as exc:
        logger.warning("Task scene initialisation failed: %s", exc)


def trigger_task_reset_event(env_cfg: Any, event_name: str, env: Any) -> bool:
    """Fire a task EventManager term by name. Returns True when it ran."""
    event_manager = getattr(env_cfg, "event_manager", None)
    if event_manager is None:
        return False
    event_manager.trigger(event_name, env)
    return True


def configure_gui_viewport(env: Any, viewport_preference: str) -> None:
    """Point the GUI viewport at the preferred camera. No-op when running headless."""
    try:
        import omni.kit.viewport.utility as vp_utils
        from pxr import UsdGeom
    except Exception:
        return

    try:
        vp = vp_utils.get_active_viewport()
        if vp is None:
            return
        camera_paths = [str(prim.GetPath()) for prim in env.sim.stage.Traverse() if prim.IsA(UsdGeom.Camera)]
    except Exception as exc:
        logger.warning("Viewport camera discovery failed: %s", exc)
        return
    if not camera_paths:
        logger.info("No cameras in the stage; leaving the viewport camera untouched")
        return

    world_cams = [p for p in camera_paths if "PerspectiveCamera" in p or "world_camera" in p.lower()]
    front_cams = [p for p in camera_paths if "front_cam" in p.lower()]
    default_front = "/World/envs/env_0/Robot/d435_link/front_cam"

    if viewport_preference == "front":
        cam_path = front_cams[0] if front_cams else default_front
    elif world_cams:
        cam_path = world_cams[0]
    elif front_cams:
        cam_path = front_cams[0]
    else:
        cam_path = default_front

    try:
        vp.set_active_camera(cam_path)
        logger.info("Viewport camera -> %s (active=%s)", cam_path, vp.get_active_camera())
    except Exception as exc:
        logger.warning("Failed to set viewport camera %s: %s", cam_path, exc)


@dataclass
class _ReplayInitData:
    object_states: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    episode_seed: int | None = None
    episode_seed_source: str = ""


class ReplayStateRestorer:
    """Restore recorded object poses to the state captured at recording start."""

    _FIELD_SUFFIXES = {
        "_position": "position",
        "_orientation": "orientation",
        "_linear_velocity": "linear_velocity",
        "_angular_velocity": "angular_velocity",
    }

    def __init__(self, replay_file: str) -> None:
        self._replay_file = replay_file
        self._cache: _ReplayInitData | None = None

    def _load(self) -> _ReplayInitData:
        if self._cache is not None:
            return self._cache
        if not self._replay_file:
            self._cache = _ReplayInitData()
            return self._cache

        replay_path = Path(self._replay_file).expanduser().resolve()
        object_states: dict[str, dict[str, np.ndarray]] = {}
        episode_seed: int | None = None
        seed_source = ""

        with np.load(replay_path, allow_pickle=True) as data:
            self._extract_states(data, "episode_init_env_obj_", object_states, take_frame_zero=False)
            if not object_states:
                self._extract_states(data, "env_obj_", object_states, take_frame_zero=True)
                if object_states:
                    logger.info("episode_init_env_obj_* missing; using frame 0 of env_obj_* instead")
            if "episode_object_seed" in data:
                episode_seed = int(np.asarray(data["episode_object_seed"]).item())
            if "episode_object_seed_source" in data:
                seed_source = str(np.asarray(data["episode_object_seed_source"]).item())

        self._cache = _ReplayInitData(
            object_states=object_states,
            episode_seed=episode_seed,
            episode_seed_source=seed_source,
        )
        return self._cache

    def _extract_states(
        self,
        data: Any,
        prefix: str,
        target: dict[str, dict[str, np.ndarray]],
        *,
        take_frame_zero: bool,
    ) -> None:
        for key in data.files:
            if not key.startswith(prefix):
                continue
            for suffix, field_name in self._FIELD_SUFFIXES.items():
                if not key.endswith(suffix):
                    continue
                object_name = key[len(prefix) : -len(suffix)]
                value = np.asarray(data[key]).copy()
                if take_frame_zero and value.ndim >= 1:
                    value = value[0].copy()
                target.setdefault(object_name, {})[field_name] = value
                break

    def restore_if_needed(self, env: Any) -> bool:
        """Re-apply the recorded initial state. Returns True when something was restored."""
        if not self._replay_file:
            return False
        init_data = self._load()

        specs = get_recordable_env_object_specs(env.cfg)
        configured_names = {str(s["record_name"]) for s in specs if s.get("record_name")}
        spec_by_name = {str(s["record_name"]): s for s in specs if s.get("record_name")}
        seed = init_data.episode_seed
        seed_source = init_data.episode_seed_source or "recorded"
        if seed is not None and seed >= 0:
            set_current_episode_object_seed(env.cfg, seed, seed_source)
        task_handled: set[str] = set()
        seed_applied: set[str] = set()

        task_restore = getattr(env.cfg, "restore_replay_initial_env_state", None)
        if callable(task_restore):
            try:
                handled = task_restore(
                    env,
                    episode_seed=seed,
                    episode_seed_source=seed_source,
                    object_states=init_data.object_states,
                )
                if handled:
                    task_handled = {str(name) for name in handled}
                    logger.info("Task-specific replay restore handled: %s", sorted(task_handled))
            except Exception as exc:
                logger.warning("Task-specific replay restore failed: %s", exc)

        # Prim-path objects such as the doubledesk basket can pick up authored xform
        # stacks when snapped to an explicit world pose. Rebuilding them from the
        # recorded episode seed keeps the init state identical to recording time.
        seed_preferred = {
            name
            for name, spec in spec_by_name.items()
            if spec.get("prim_paths") and not spec.get("scene_keys") and name not in task_handled
        }
        if seed is not None and seed_preferred:
            applied = apply_deterministic_object_resets_with_seed(
                env.cfg,
                env,
                episode_seed=seed,
                seed_source=seed_source,
                selected_record_names=seed_preferred,
            )
            if applied:
                seed_applied = {entry.split("->", 1)[0] for entry in applied if "->" in entry}
                logger.info("Rebuilt prim-path objects from episode seed %d: %s", seed, sorted(seed_applied))

        explicit_states = {
            name: state
            for name, state in init_data.object_states.items()
            if name not in seed_applied and name not in task_handled
        }
        missing = configured_names - seed_applied - task_handled - set(explicit_states)
        missing_rebuilt = False
        if missing and seed is not None:
            applied = apply_deterministic_object_resets_with_seed(
                env.cfg,
                env,
                episode_seed=seed,
                seed_source=seed_source,
                selected_record_names={str(name) for name in missing},
            )
            if applied:
                missing_rebuilt = True
                logger.info(
                    "Replay file has no explicit init state for %s; rebuilt from episode seed %d",
                    sorted(missing),
                    seed,
                )

        if not explicit_states:
            return bool(seed_applied or task_handled or missing_rebuilt)
        return bool(
            apply_explicit_env_object_states(env, env.cfg, explicit_states, log_prefix="replay_env_init")
        )