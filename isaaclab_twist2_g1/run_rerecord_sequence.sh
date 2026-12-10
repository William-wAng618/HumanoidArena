#!/usr/bin/env bash
# Run the rerecord backends one after the other instead of concurrently.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SEQUENTIAL=1
export TWIST2_PARALLEL_JOBS="${TWIST2_PARALLEL_JOBS:-1}"
export SONIC_PARALLEL_JOBS="${SONIC_PARALLEL_JOBS:-1}"
exec bash "${SCRIPT_DIR}/run_rerecord.sh" "$@"
