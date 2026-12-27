#!/usr/bin/env python3
"""Single unified CLI entrypoint for converting HumanoidArena NPZ datasets to LeRobot refpose_v3_1."""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_ISAACLAB_ROOT = _THIS_DIR.parents[1]
if str(_ISAACLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_ISAACLAB_ROOT))

from tools.data_tools.lerobot_convert.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
