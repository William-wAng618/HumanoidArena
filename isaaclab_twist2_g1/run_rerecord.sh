#!/usr/bin/env bash
set -euo pipefail

# Unified multicam rerecord launcher.
# Usage:
#   bash run_rerecord.sh [rerecord_multicam.py args...]
# Examples:
#   bash run_rerecord.sh /path/to/v33_raw/HOI_pp_box/sonic --dry-run
#   bash run_rerecord.sh --backend auto /path/to/v33_raw/HOI_pp_box --parallel-jobs 4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${UNITREE_SIM_PYTHON:-${PYTHON_BIN:-python3}}"

exec "${PYTHON_BIN}" -u "${SCRIPT_DIR}/tools/data_tools/rerecord_multicam.py" "$@"
