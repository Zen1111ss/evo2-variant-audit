#!/usr/bin/env bash
# Next session: confirm the SAE fix and pick ONE model for the whole project.
#   1) compare evo2_7b / 262k / base with the first 16 letters dropped
#   2) rerun step 03 on the two main models with the fix
# Then pack results. Run with:
#   mkdir -p logs && nohup bash scripts/session_sae_fix.sh > logs/sae_fix.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
if [ ! -f "${VENV_DIR:-$HOME/venvs/evo2}/bin/activate" ]; then bash scripts/setup_env.sh; fi
source "${VENV_DIR:-$HOME/venvs/evo2}/bin/activate"
bash scripts/download_brca1.sh
python scripts/diag_sae.py --models evo2_7b evo2_7b_262k evo2_7b_base --out results/summaries/diag_sae_skip16.json
python scripts/03_sae_features.py --model evo2_7b
python scripts/03_sae_features.py --model evo2_7b_262k
echo "SAE FIX DONE  $(date)"
bash scripts/pack_results.sh
