#!/usr/bin/env bash
# One command for a fresh, throwaway JupyterHub server: set up, run Phase 0,
# and pack the results into ONE file to download before stopping the server.
#
#   cd ~ && git clone https://github.com/Zen1111ss/evo2-variant-audit.git
#   cd evo2-variant-audit && mkdir -p logs
#   nohup bash scripts/session_phase0.sh > logs/session.log 2>&1 &
#   tail -f logs/session.log
#
# Keep the browser tab open while it runs: the hub may shut down servers that
# look idle, and everything outside your downloads is wiped when it stops.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/summaries
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

echo "=== [1/4] environment  $(date)"
bash scripts/setup_env.sh
source "${VENV_DIR:-$HOME/venvs/evo2}/bin/activate"

echo "=== [2/4] data + weights  $(date)"
bash scripts/download_brca1.sh
pytest -q
python scripts/prefetch_weights.py --models ${MODELS:-evo2_7b evo2_7b_262k}

echo "=== [3/4] Phase 0 runs  $(date)"
status=0
bash scripts/run_phase0.sh || status=$?

echo "=== [4/4] packing results  $(date)"
bash scripts/pack_results.sh
exit $status
