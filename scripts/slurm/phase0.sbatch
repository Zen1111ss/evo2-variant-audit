#!/bin/bash
# Phase 0 on one GPU: smoke test -> BRCA1 reproduction -> SAE features.
# Edit the #SBATCH lines for your cluster (partition/account names differ):
#   sinfo -s          lists partitions
#   sbatch scripts/slurm/phase0.sbatch
#SBATCH --job-name=evo2-phase0
#SBATCH --partition=gpu            # <- change to your GPU partition
#SBATCH --gres=gpu:1               # one A100/H100-class GPU (Ampere or newer)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}"

eval "$(conda shell.bash hook)"
conda activate evo2

# Model weights are large (~14 GB per 7B checkpoint). Keep them on scratch/work
# storage, not your small home quota. Change this path for your cluster.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

nvidia-smi
python scripts/01_smoke_test.py --model evo2_7b
python scripts/02_brca1_zero_shot.py --model evo2_7b --limit 60     # fast sanity run first
python scripts/02_brca1_zero_shot.py --model evo2_7b                # full ~3,900 variants
python scripts/03_sae_features.py --model evo2_7b_262k              # model Arc's SAE notebook uses
python scripts/03_sae_features.py --model evo2_7b                   # model we score with
