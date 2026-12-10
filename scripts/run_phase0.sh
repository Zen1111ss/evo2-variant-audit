#!/usr/bin/env bash
# Phase 0 without Slurm (JupyterHub / single GPU machine). Keeps running if the
# browser tab closes when started with:
#   nohup bash scripts/run_phase0.sh > logs/phase0.log 2>&1 &
#   tail -f logs/phase0.log          # watch progress
# Stops at the first failing step. Each step writes results/summaries/*.json.
set -euo pipefail
mkdir -p logs
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

# Some images set TRITON_PTXAS_PATH to a system CUDA 13 toolkit, which the
# Triton version Evo 2 uses (3.3) rejects. Use the tools bundled with Triton.
TRITON_BIN="$(python -c 'import os, triton; print(os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin"))')"
export TRITON_PTXAS_PATH="$TRITON_BIN/ptxas" TRITON_CUOBJDUMP_PATH="$TRITON_BIN/cuobjdump" TRITON_NVDISASM_PATH="$TRITON_BIN/nvdisasm"
echo "Triton tools: $("$TRITON_PTXAS_PATH" --version | tail -1)"
nvidia-smi
python scripts/01_smoke_test.py --model evo2_7b
python scripts/02_brca1_zero_shot.py --model evo2_7b --limit 60
python scripts/02_brca1_zero_shot.py --model evo2_7b
python scripts/03_sae_features.py --model evo2_7b
python scripts/03_sae_features.py --model evo2_7b_262k
echo "PHASE 0 DONE  $(date)"
bash scripts/pack_results.sh
