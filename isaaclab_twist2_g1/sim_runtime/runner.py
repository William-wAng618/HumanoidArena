"""SimulationRunner: assembly, main loop, and shutdown."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from collections import deque
from typing import Any

import torch

from action_provider.action_base import ReplayComplete
from action_provider.create_action_provider import create_action_provider
from layeredcontrol.robot_control_system import ControlConfig, RobotController
from tools.get_reward import get_reward_debug_string

from sim_runtime.cli import RuntimeConfig
from sim_runtime.eval_video import (
    AsyncEvalVideoWriter,
    capture_camera_rgb,
    resolve_capture_camera,
)
from sim_runtime.io_bridges import LiveIOBridge
from sim_runtime.scene_setup import (
    ReplayStateRestorer,
    build_env_cfg,
    configure_gui_viewport,
    create_env,
    initialize_task_scene,
    trigger_task_reset_event,
)

logger = logging.getLogger(__name__)


class _LoopStats:
    """Track control-loop frequency and report it every N seconds."""

    def __init__(self, interval_s: float, window: int = 100) -> None:
        self._interval_s = interval_s
        self._start_time = time.monotonic()
        self._last_report = self._start_time
        self._last_step = self._start_time
        self._recent_dts: deque[float] = deque(maxlen=window)

    def tick(self, loop_count: int) -> None:
        now = time.monotonic()
        self._recent_dts.append(now - self._last_step)
        self._last_step = now

        if now - self._last_report < self._interval_s:
            return

        elapsed = now - self._start_time
        avg_hz = loop_count / elapsed if elapsed > 0 else 0.0
        avg_dt = sum(self._recent_dts) / len(self._recent_dts) if self._recent_dts else 0.0
        moving_hz = 1.0 / avg_dt if avg_dt > 0 else 0.0
        min_dt = min(self._recent_dts) if self._recent_dts else 0.0
        max_dt = max(self._recent_dts) if self._recent_dts else 0.0
        logger.info(
            "Loop stats | steps=%d elapsed=%.1fs avg=%.2fHz moving=%.2fHz range=%.2f-%.2fHz avg_dt=%.2fms",
            loop_count,
            elapsed,
            avg_hz,
            moving_hz,
            (1.0 / max_dt if max_dt > 0 else 0.0),
            (1.0 / min_dt if min_dt > 0 else 0.0),
            avg_dt * 1000.0,
        )
        self._last_report = now


class SimulationRunner:
    """Own the environment, controller, IO bridges, and main loop lifecycle."""

    def __init__(
        self,
        *,
        args_cli: argparse.Namespace,
        runtime_cfg: RuntimeConfig,
        simulation_app: Any,
    ) -> None:
        self.args = args_cli
        self.cfg = runtime_cfg
        self.simulation_app = simulation_app

        self.env_cfg: Any = None
        self.env: Any = None
        self.action_provider: Any = None
        self.controller: RobotController | None = None
        self.restorer = ReplayStateRestorer(args_cli.replay_file)
        self.io_bridge = LiveIOBridge(args_cli, runtime_cfg, self.restorer)
        self.eval_video: AsyncEvalVideoWriter | None = None
        self._capture_camera: str | None = None

        self._legacy_json_files: list[str] = []
        self._legacy_json_index = 0

        self._stop_requested = False
        self._stop_signal: int | None = None
        self._shutdown_done = False

    # -- setup -------------------------------------------------------------

    def setup(self) -> None:
        """Build the environment and every long-lived collaborator."""
        self._log_banner()

        # Must run before create_env: friction is written while the Articulation is
        # constructed, so a shim installed afterwards never takes effect.
        if self.args.gmt_backend == "mimic_lite" or self.args.action_source == "mimic_lite_wholebody":
            from compat import patch_articulation_friction_writeback

            patch_articulation_friction_writeback()

        self.env_cfg = build_env_cfg(self.args)
        self.env = create_env(self.args, self.env_cfg)
        initialize_task_scene(self.env, self.env_cfg, self.args)

        self.env.sim.reset()
        self.env.reset()
        self._run_startup_task_reset()
        configure_gui_viewport(self.env, self.args.viewport_camera)

        self.io_bridge.start(self.env)
        if self.cfg.is_legacy_json_replay:
            from tools.data_json_load import get_data_json_list

            self._legacy_json_files = get_data_json_list(self.args.file_path)
            logger.info("Loaded %d legacy replay JSON files", len(self._legacy_json_files))

        control_config = self._build_control_config()
        self.action_provider = create_action_provider(self.env, self.args)
        if self.action_provider is None:
            raise RuntimeError(
                "create_action_provider returned None for " + str(self.args.action_source)
            )

        self.controller = RobotController(self.env, control_config)
        self.controller.set_action_provider(self.action_provider)
        # camera_state.py reads this attribute directly.
        self.env.action_provider = self.action_provider

        self._start_recording_if_pending()

        if self.args.enable_profiling:
            self.controller.set_profiling(True, self.args.profile_interval)
        else:
            self.controller.set_profiling(False)

        if self.args.eval_video_path:
            # Only build the writer when a camera actually exists: constructing it
            # opens the output file, so a missing camera would leave a zero-frame,
            # unplayable mp4 behind that still passes an existence check.
            self._capture_camera = resolve_capture_camera(self.env, self.args.eval_video_camera)
            if self._capture_camera is None:
                logger.warning(
                    "No camera available for --eval_video_path (%s); no video will be written",
                    self.args.eval_video_camera,
                )
            else:
                logger.info("Eval video camera: %s", self._capture_camera)
                self.eval_video = AsyncEvalVideoWriter(self.args.eval_video_path, self.args.video_fps)

    def _log_banner(self) -> None:
        logger.info("=" * 60)
        logger.info(
            "Simulation start | task=%s action_source=%s input=%s backend=%s",
            self.args.task,
            self.args.action_source,
            self.args.input_source or "legacy",
            self.args.gmt_backend or "legacy",
        )
        if self.args.input_source == "vla":
            logger.info(
                "VLA schema: unitree_g1_gmt_refpose_v3_1 (observation.state=64D, action=40D)"
            )
        logger.info("=" * 60)

    def _install_signal_handlers(self):
        """First SIGINT/SIGTERM stops the loop; a second one exits immediately.

        Uses os.write instead of logging: logging is not async-signal-safe and can
        raise 'reentrant call' if the signal lands mid-flush.
        """
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_alarm = signal.getsignal(signal.SIGALRM)

        def _handle(signum, _frame):
            if not self._stop_requested:
                self._stop_requested = True
                self._stop_signal = signum
                try:
                    os.write(2, (chr(10) + 'Signal ' + str(signum) + ' received; stopping after the current step...' + chr(10)).encode())
                except OSError:
                    pass
                if self.controller is not None:
                    try:
                        self.controller.is_running = False
                    except Exception:
                        pass
                # A loop blocked inside controller.step() would ignore this signal
                # forever, so arm a hard-exit watchdog and make one signal enough.
                try:
                    grace = int(os.environ.get('SIM_SIGNAL_GRACE_SECONDS', '15'))
                    signal.alarm(max(grace, 1))
                except Exception:
                    pass
                return
            try:
                os.write(2, (chr(10) + 'Second signal ' + str(signum) + ' received; exiting immediately.' + chr(10)).encode())
            except OSError:
                pass
            os._exit(128 + signum)

        def _force_exit(_signum, _frame):
            try:
                os.write(2, (chr(10) + 'Graceful stop timed out; forcing exit.' + chr(10)).encode())
            except OSError:
                pass
            os._exit(128 + int(self._stop_signal or 15))

        signal.signal(signal.SIGALRM, _force_exit)
        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        return prev_sigint, prev_sigterm, prev_alarm

    def _run_startup_task_reset(self) -> None:
        if not getattr(self.env_cfg, "startup_task_reset_enabled", True):
            logger.info("Startup reset_all_self skipped by task config")
            return
        try:
            trigger_task_reset_event(self.env_cfg, "reset_all_self", self.env)
            self.restorer.restore_if_needed(self.env)
            debug_hook = getattr(self.env_cfg, "debug_after_startup_reset", None)
            if callable(debug_hook):
                debug_hook(self.env, self.args)
        except Exception as exc:
            logger.warning("Startup reset_all_self failed: %s", exc)

    def _build_control_config(self):
        """Derive the controller step rate from the frozen runtime config.

        This must not mutate self.args: routing is already final by the time setup()
        runs, and mutating it here silently breaks input-guard and legacy replay.
        """
        if self.cfg.use_wholebody:
            step_hz = self._policy_hz()
            physics_dt = getattr(self.env, "physics_dt", None) or self.env_cfg.sim.dt
            if self.args.step_hz != step_hz:
                logger.info(
                    "Overriding step_hz %d -> %dHz to match %s policy rate (dt=%s decimation=%s)",
                    self.args.step_hz,
                    step_hz,
                    self.args.action_source,
                    physics_dt,
                    self.env_cfg.decimation,
                )
            else:
                logger.info(
                    "Wholebody runtime: source=%s step_hz=%dHz (dt=%s decimation=%s)",
                    self.args.action_source,
                    step_hz,
                    physics_dt,
                    self.env_cfg.decimation,
                )
        else:
            step_hz = self.args.step_hz

        return ControlConfig(
            step_hz=step_hz,
            replay_mode=self.args.replay_data,
            use_rl_action_mode=self.cfg.use_wholebody,
        )

    def _policy_hz(self) -> int:
        physics_dt = getattr(self.env, "physics_dt", None) or self.env_cfg.sim.dt
        return int(round(1.0 / (physics_dt * self.env_cfg.decimation)))

    def _start_recording_if_pending(self) -> None:
        """Start recording right after env.reset() so the initial state is captured."""
        if not getattr(self.action_provider, "_should_start_recording_on_first_call", False):
            return
        logger.info("Starting recording immediately after env.reset()")
        begin_fn = getattr(self.action_provider, "_begin_episode_recording", None)
        if callable(begin_fn):
            begin_fn()
        else:
            self.action_provider.recording_manager.start_recording()
        self.action_provider._should_start_recording_on_first_call = False

    # -- main loop ---------------------------------------------------------

    def run(self) -> None:
        """Run the control loop until replay ends, a limit is hit, or a signal arrives."""
        assert self.controller is not None
        self.controller.start()
        self.io_bridge.publish_input_ready(source="startup")
        if not self.cfg.is_local_gmt_replay:
            logger.info(
                "Note: sim DDS uses channel 1; other DDS peers must use ChannelFactoryInitialize(1)."
            )

        stats = _LoopStats(interval_s=self.args.stats_interval)
        max_steps = int(self.args.max_steps or 0)
        loop_count = 0
        prev_sigint, prev_sigterm, prev_alarm = self._install_signal_handlers()

        try:
            with torch.inference_mode():
                while (
                    not self._stop_requested
                    and self.simulation_app.is_running()
                    and self.controller.is_running
                ):
                    loop_count += 1

                    if self.cfg.use_live_io:
                        self.io_bridge.tick(
                            loop_count=loop_count,
                            env=self.env,
                            env_cfg=self.env_cfg,
                            action_provider=self.action_provider,
                        )
                    elif self.cfg.is_legacy_json_replay:
                        self._step_legacy_json_replay()

                    try:
                        self.controller.step()
                    except ReplayComplete as exc:
                        logger.info("Replay completed: %s", exc)
                        self.controller.stop()
                        break

                    stats.tick(loop_count)
                    self.io_bridge.refresh_cameras_if_due(loop_count, self.env)

                    if self.eval_video is not None:
                        self.eval_video.add(capture_camera_rgb(self.env, self._capture_camera))

                    if max_steps > 0 and loop_count >= max_steps:
                        logger.info("Reached max_steps=%d; stopping", max_steps)
                        self.controller.stop()
                        break

                    if self._should_exit_after_replay_complete():
                        logger.info("Replay reached EOF and requested exit; stopping")
                        self.controller.stop()
                        break

                    if loop_count % 10 == 0:
                        self._log_reward()

                    if self.env.sim.is_stopped():
                        logger.info("Environment stopped")
                        break

            if self._stop_signal is not None:
                logger.info("Control loop exited gracefully after signal %d", self._stop_signal)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGALRM, prev_alarm)

    def _log_reward(self) -> None:
        """Print the task reward debug line to stdout.

        Raw print(), not logging: downstream replay analysis parses these lines and
        must keep receiving the original unprefixed format on stdout.
        """
        try:
            print(get_reward_debug_string(self.env), flush=True)
        except Exception as exc:
            logger.warning("Reward debug output failed: %s", exc)

    def _step_legacy_json_replay(self) -> None:
        if not self.action_provider.get_start_loop():
            return
        if self._legacy_json_index >= len(self._legacy_json_files):
            return

        sim_state, task_name = self.action_provider.load_data(
            self._legacy_json_files[self._legacy_json_index]
        )
        if task_name != self.args.task:
            raise ValueError(
                "Dataset task " + str(task_name) + " does not match running task " + str(self.args.task)
            )
        self.env.reset_to(sim_state, torch.tensor([0], device=self.env.device), is_relative=True)
        self.env.sim.reset()
        time.sleep(1.0)
        self.action_provider.start_replay()
        self._legacy_json_index += 1

    def _should_exit_after_replay_complete(self) -> bool:
        if not self.args.exit_when_replay_complete or self.action_provider is None:
            return False
        if bool(getattr(self.env, "_request_main_loop_exit", False)):
            return True
        check_fn = getattr(self.action_provider, "should_exit_after_replay_complete", None)
        if callable(check_fn):
            try:
                return bool(check_fn())
            except Exception as exc:
                logger.warning("Replay completion check failed: %s", exc)
        return False

    # -- shutdown ----------------------------------------------------------

    def shutdown(self) -> None:
        """Release every resource exactly once. Safe to call after a partial setup."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        logger.info("Cleaning up simulation resources...")

        if self.eval_video is not None:
            self.eval_video.close()
            self.eval_video = None

        if self.controller is not None:
            try:
                self.controller.stop()
            except Exception as exc:
                logger.warning("Controller stop failed: %s", exc)
            try:
                self.controller.cleanup()
            except Exception as exc:
                logger.warning("Controller cleanup failed: %s", exc)

        self.io_bridge.close()

        if self.env is not None:
            try:
                self.env.close()
            except Exception as exc:
                logger.warning("Environment close failed: %s", exc)

        logger.info("cleanup completed")
