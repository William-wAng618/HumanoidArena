#!/usr/bin/env python3
"""Single unified CLI entrypoint for multicam rerecording (sonic / twist2 / mimic_lite / auto)."""

from __future__ import annotations

from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_ISAACLAB_ROOT = _THIS_DIR.parents[1]
if str(_ISAACLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_ISAACLAB_ROOT))

from tools.data_tools.rerecord.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
