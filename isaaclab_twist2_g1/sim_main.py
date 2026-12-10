#!/usr/bin/env python3
# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""Thin entrypoint for the Isaac Lab simulation.

Isaac Lab requires a strict startup order:

    1. Parse arguments and set every environment variable read at task-import time.
    2. Start the Omniverse application (AppLauncher).
    3. Import the task registry and the runtime, now that the app exists.
    4. Run setup/loop, then tear everything down.

Anything that touches omni/pxr/tasks must stay in phase 3 or later. The four
phases below are the only place that ordering is expressed.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Phase 0: pin the project root before any project module is imported.
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    _configure_logging()
    logger = logging.getLogger("sim_main")

    # Phase 1: arguments, routing, and import-time environment variables.
    from isaaclab.app import AppLauncher

    from sim_runtime.cli import apply_pre_import_environment, parse_and_prepare_args

    args_cli, runtime_cfg = parse_and_prepare_args(
        project_root=PROJECT_ROOT,
        add_app_launcher_args=AppLauncher.add_app_launcher_args,
    )
    apply_pre_import_environment(args_cli)

    if args_cli.setpgrp:
        try:
            os.setpgrp()
            logger.info("Detached to a new process group: pgid=%d", os.getpgrp())
        except OSError as exc:
            logger.warning("Failed to set process group: %s", exc)

    # Phase 2: start the Omniverse application.
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # Phase 3: safe to import task and simulation modules now.
    import tasks  # noqa: F401  (registers the gym environments)

    from sim_runtime.runner import SimulationRunner

    runner = SimulationRunner(
        args_cli=args_cli,
        runtime_cfg=runtime_cfg,
        simulation_app=simulation_app,
    )

    exit_code = 0
    try:
        runner.setup()
        runner.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception:
        logger.exception("Unhandled exception in the simulation runner")
        exit_code = 1
    finally:
        # Phase 4: single idempotent teardown.
        runner.shutdown()
        try:
            simulation_app.close()
        except Exception as exc:
            logger.warning("Failed to close simulation_app cleanly: %s", exc)
        logger.info("Simulation exited (code=%d)", exit_code)

    return exit_code


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        # OmniKit and DDS worker threads keep the interpreter alive after all
        # resources are closed. This must run even when main() raises, otherwise
        # the process hangs here instead of exiting.
        os._exit(code)
