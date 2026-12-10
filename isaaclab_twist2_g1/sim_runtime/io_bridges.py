"""Image streaming, DDS/Redis state bridges, and the shared reset dispatcher."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Any, Callable

from action_provider.reset_control import (
    clear_reset_trigger,
    create_redis_client,
    publish_input_ready,
    publish_reset_complete,
    read_reset_trigger,
)
from dds.dds_create import create_dds_objects, create_dds_objects_replay
from image_server.image_server import ImageServer

from sim_runtime.cli import RuntimeConfig
from sim_runtime.scene_setup import ReplayStateRestorer, trigger_task_reset_event
from tools.data_json_load import sim_state_to_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraStream:
    camera_name: str
    port: int
    suffix: str
    xrobot_port_offset: int
    required: bool


def _camera_streams(args: argparse.Namespace) -> list[CameraStream]:
    streams: list[CameraStream] = []
    if not args.disable_front_camera:
        streams.append(CameraStream("front_camera", args.image_zmq_port, "", 0, required=True))
    if args.enable_world_camera:
        streams.append(CameraStream("world_camera", args.world_camera_port, "_world", 1, required=False))
    if args.enable_wrist_cameras:
        streams.append(CameraStream("left_wrist_camera", args.left_wrist_camera_port, "_left_wrist", 2, required=False))
        streams.append(CameraStream("right_wrist_camera", args.right_wrist_camera_port, "_right_wrist", 3, required=False))
    return streams


def _build_image_server(args: argparse.Namespace, stream: CameraStream) -> ImageServer:
    redis_channel = args.image_redis_channel + stream.suffix if args.image_redis_channel else ""
    return ImageServer(
        fps=args.image_fps,
        port=stream.port,
        Unit_Test=False,
        transport=args.image_transport,
        redis_host=args.image_redis_host,
        redis_port=args.image_redis_port,
        redis_db=args.image_redis_db,
        redis_key_prefix=args.image_redis_key_prefix + stream.suffix,
        redis_channel=redis_channel,
        dds_topic=args.image_dds_topic + stream.suffix,
        xrobot_host=args.image_xrobot_host,
        xrobot_port=args.image_xrobot_port + stream.xrobot_port_offset,
        xrobot_bitrate=args.image_xrobot_bitrate,
        xrobot_width=None,
        xrobot_height=None,
        xrobot_ffmpeg=args.image_xrobot_ffmpeg or None,
        camera_name=stream.camera_name,
    )


class CameraStreamManager:
    """Own every ImageServer for the run and release them exactly once."""

    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self._servers: list[ImageServer] = []
        self._closed = False

    def start(self) -> None:
        for stream in _camera_streams(self._args):
            try:
                server = _build_image_server(self._args, stream)
                self._servers.append(server)
                logger.info("ImageServer(%s) streaming on port %d", stream.camera_name, stream.port)
            except Exception as exc:
                if stream.required:
                    raise RuntimeError(
                        f"Failed to start required ImageServer({stream.camera_name})"
                    ) from exc
                logger.warning("Optional ImageServer(%s) unavailable: %s", stream.camera_name, exc)
        logger.info("Image servers started: %d", len(self._servers))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for idx, server in enumerate(self._servers):
            try:
                server._close()
            except Exception as exc:
                logger.warning("Failed to close ImageServer[%d]: %s", idx, exc)
        self._servers.clear()
        try:
            from tasks.common_observations.camera_state import multi_image_writer

            multi_image_writer.cleanup()
        except Exception as exc:
            logger.debug("Camera shared-memory cleanup skipped: %s", exc)


class LiveIOBridge:
    """Publish sim state, poll reset commands, and serve input-ready pings."""

    def __init__(
        self,
        args: argparse.Namespace,
        runtime_cfg: RuntimeConfig,
        restorer: ReplayStateRestorer,
    ) -> None:
        self._args = args
        self._runtime_cfg = runtime_cfg
        self._restorer = restorer

        self.camera_streams = CameraStreamManager(args)
        self._reset_pose_dds: Any = None
        self._sim_state_dds: Any = None
        self._dds_manager: Any = None
        self._redis_client: Any = None
        self._camera_update_fn: Callable[[Any], Any] | None = None
        self._closed = False

    def start(self, env: Any) -> None:
        if self._runtime_cfg.is_local_gmt_replay:
            logger.info("Local GMT replay: no image servers, no DDS")
            return

        if self._runtime_cfg.is_legacy_json_replay:
            create_dds_objects_replay(self._args, env)
            logger.info("Legacy JSON replay DDS created")
            return

        self.camera_streams.start()
        self._reset_pose_dds, self._sim_state_dds, self._dds_manager = create_dds_objects(self._args, env)

        try:
            self._redis_client = create_redis_client(
                host=self._args.sonic_redis_host,
                port=self._args.sonic_redis_port,
                decode_responses=True,
            )
        except Exception as exc:
            logger.warning("Reset Redis client unavailable: %s", exc)

        if self._args.enable_cameras:
            try:
                from tasks.common_observations.camera_state import get_camera_image

                self._camera_update_fn = get_camera_image
                logger.info("Camera shared-memory refresh enabled")
            except Exception as exc:
                logger.warning("Camera shared-memory refresh unavailable: %s", exc)

    def publish_input_ready(self, *, source: str) -> dict[str, Any] | None:
        backend = self._runtime_cfg.input_guard_backend
        if backend is None:
            return None
        try:
            payload = publish_input_ready(
                backend=backend,
                redis_client=self._redis_client,
                source=source,
            )
            logger.info(
                "Input guard ready: backend=%s source=%s ts_ms=%s epoch=%s",
                backend,
                source,
                payload.get("ready_timestamp_ms"),
                payload.get("epoch_id"),
            )
            return payload
        except Exception as exc:
            logger.warning("Failed to publish input guard (%s): %s", source, exc)
            return None

    def tick(self, *, loop_count: int, env: Any, env_cfg: Any, action_provider: Any) -> None:
        if not self._runtime_cfg.use_live_io:
            return
        if loop_count % 10 == 0 and self._sim_state_dds is not None:
            env_state_json = sim_state_to_json(env.scene.get_state())
            self._sim_state_dds.write_sim_state_data({"init_state": env_state_json, "task_name": self._args.task})
        self._poll_redis_reset(loop_count, env, env_cfg, action_provider)
        self._poll_dds_reset(env, env_cfg, action_provider)

    def refresh_cameras_if_due(self, loop_count: int, env: Any) -> None:
        if self._camera_update_fn is None or loop_count % 3 != 0:
            return
        try:
            self._camera_update_fn(env)
        except Exception as exc:
            if loop_count % 300 == 0:
                logger.warning("Camera shared-memory refresh failed: %s", exc)

    def _poll_redis_reset(self, loop_count: int, env: Any, env_cfg: Any, action_provider: Any) -> None:
        if self._redis_client is None:
            return
        try:
            command = read_reset_trigger(redis_client=self._redis_client)
            if loop_count % 50 == 0:
                logger.debug("Redis reset trigger poll: %s", command)
            if not command:
                return
            category = str(command.get("reset_category", "2"))
            logger.info("Redis reset request: category=%s", category)
            self._apply_reset(category, env, env_cfg, action_provider)
            clear_reset_trigger(redis_client=self._redis_client)
        except Exception as exc:
            if loop_count % 100 == 0:
                logger.warning("Redis reset poll failed: %s", exc)

    def _poll_dds_reset(self, env: Any, env_cfg: Any, action_provider: Any) -> None:
        if self._reset_pose_dds is None:
            return
        command = self._reset_pose_dds.get_reset_pose_command()
        if command is None:
            return
        category = str(command.get("reset_category"))
        logger.info("DDS reset request: category=%s", category)
        if category in ("1", "2"):
            self._apply_reset(category, env, env_cfg, action_provider)
            self._reset_pose_dds.write_reset_pose_command(-1)

    def _apply_reset(self, category: str, env: Any, env_cfg: Any, action_provider: Any) -> None:
        if category == "1":
            logger.info("Reset: objects only")
            trigger_task_reset_event(env_cfg, "reset_object_self", env)
            self._restorer.restore_if_needed(env)
            _call_first(action_provider, ("on_env_objects_reset",))
            return

        if category == "2":
            logger.info("Reset: robot and objects")
            trigger_task_reset_event(env_cfg, "reset_all_self", env)
            self._restorer.restore_if_needed(env)
            _call_first(action_provider, ("on_env_reset", "_reset_internal_buffers"))
            self.publish_input_ready(source="reset_all")
            return

        if category == "3":
            logger.info("Reset: full PhysX restart")
            env.sim.reset()
            env.reset()
            trigger_task_reset_event(env_cfg, "reset_all_self", env)
            self._restorer.restore_if_needed(env)
            _call_first(action_provider, ("on_env_reset", "_reset_internal_buffers"))
            self.publish_input_ready(source="complete_reset")
            try:
                publish_reset_complete(redis_client=self._redis_client)
            except Exception as exc:
                logger.warning("Failed to publish reset_complete: %s", exc)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.camera_streams.close()
        if self._dds_manager is not None:
            try:
                self._dds_manager.stop_all_communication()
            except Exception as exc:
                logger.warning("Failed to stop DDS manager: %s", exc)


def _call_first(obj: Any, method_names: tuple[str, ...]) -> None:
    """Call the first available method on obj, if any."""
    if obj is None:
        return
    for name in method_names:
        method = getattr(obj, name, None)
        if callable(method):
            method()
            return