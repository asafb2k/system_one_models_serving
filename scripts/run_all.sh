#!/usr/bin/env bash
# Run every engine variant (one container each, so only one model is on the GPU), then compare.
# Usage (host, Git Bash): bash scripts/run_all.sh [variant ...]
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
VARIANTS=${*:-base mm mm_graphs mm_fp8 mm_graphs_fp8}
mkdir -p runs
for v in $VARIANTS; do
  echo "=== $v"
  MSYS_NO_PATHCONV=1 docker compose run --rm -T bench timeout 2400 python scripts/bench_engines.py --variant "$v" \
    > "runs/$v.log" 2>&1 || echo "!!! $v failed (see runs/$v.log)"
  grep -E '^\{|^\[grid\]|^\[fidelity\]|Error' "runs/$v.log" | grep -v FutureWarning
done
MSYS_NO_PATHCONV=1 docker compose run --rm -T bench python scripts/compare.py
