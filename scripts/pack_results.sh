#!/usr/bin/env bash
# Put everything worth keeping into results_<time>.tar.gz in the repo folder.
# Download that one file (right-click > Download in the Jupyter file browser).
set -uo pipefail
cd "$(dirname "$0")/.."
out="results_$(date +%Y%m%d_%H%M).tar.gz"
tar -czf "$out" --ignore-failed-read results/summaries results/brca1 results/sae logs 2>/dev/null
ls -lh "$out"
echo "DOWNLOAD THIS FILE BEFORE STOPPING THE SERVER: $(pwd)/$out"
