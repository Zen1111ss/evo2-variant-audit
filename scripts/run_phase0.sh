#!/usr/bin/env bash
# Phase 0 without Slurm (JupyterHub / single GPU machine). Keeps running if the
# browser tab closes when started with:
#   nohup bash scripts/run_phase0.sh > logs/phase0.log 2>&1 &
#   tail -f logs/phase0.log          # watch progress
# Stops at the first failing step. Each step writes results/summaries/*.json.
set -euo pipefail
mkdir -p logs
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
nvidia-smi
python scripts/01_smoke_test.py --model evo2_7b
python scripts/02_brca1_zero_shot.py --model evo2_7b --limit 60
python scripts/02_brca1_zero_shot.py --model evo2_7b
python scripts/03_sae_features.py --model evo2_7b
python scripts/03_sae_features.py --model evo2_7b_262k
echo "PHASE 0 DONE  $(date)"
bash scripts/pack_results.sh
