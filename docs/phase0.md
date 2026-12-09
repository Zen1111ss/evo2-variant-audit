# Phase 0: run Evo 2 and the SAE on the cluster

Goal: prove the pipeline works before doing any new science.

1. Evo 2 7B loads on our GPU and gives sensible scores.
2. We reproduce Arc's zero-shot BRCA1 result (same data, same window, same scoring).
3. The public Goodfire layer-26 SAE loads, rebuilds layer-26 activations well,
   and its known features fire where they should.

## What you need

- One NVIDIA GPU, **Ampere or newer** (A100, A40, L40, H100, RTX 30xx/40xx).
  The 7B model in bfloat16 needs about 14 GB for weights; 40 GB+ cards are comfortable.
  V100 will not work (Flash Attention 2 does not support it).
- conda (Miniforge/Anaconda), CUDA 12.x drivers.
- ~35 GB of disk for weights (two 7B checkpoints + the SAE). Put it on scratch, not home.

## Steps

```bash
# 0. Get the code (login node)
git clone https://github.com/Zen1111ss/evo2-variant-audit.git
cd evo2-variant-audit

# 1. Environment (once). Run on a node that has CUDA; see comments in the script.
bash scripts/setup_env.sh
conda activate evo2

# 2. Data + weights (login node, needs internet)
bash scripts/download_brca1.sh
export HF_HOME=/path/on/scratch/hf_cache        # <- your scratch path
python scripts/prefetch_weights.py --models evo2_7b evo2_7b_262k
pytest                                           # all tests should pass, incl. the BRCA1 data check

# 3a. Interactive first try (recommended for the very first run)
srun --gres=gpu:1 --mem=64G --time=01:00:00 --pty bash
conda activate evo2 && export HF_HOME=/path/on/scratch/hf_cache HF_HUB_OFFLINE=1
python scripts/01_smoke_test.py --model evo2_7b
python scripts/02_brca1_zero_shot.py --model evo2_7b --limit 60

# 3b. Full Phase 0 as a batch job (edit partition/paths in the file first)
sbatch scripts/slurm/phase0.sbatch
```

If your cluster does not use Slurm, run the five `python` lines from
`scripts/slurm/phase0.sbatch` one after another on a GPU machine.

## What "working" looks like

| Step | Output file | Pass if |
|---|---|---|
| 01 smoke test | `results/summaries/01_smoke_evo2_7b.json` | all `checks` true (real DNA scores higher than shuffled DNA; layer 26 is length x 4096) |
| 02 BRCA1 | `results/summaries/02_brca1_evo2_7b.json`, plot in `results/brca1/` | AUROC around or above **0.73** (Arc's figure with the smaller 1B model). Around 0.5 = something is broken |
| 03 SAE | `results/summaries/03_sae_<model>.json` | high `fraction_variance_explained`, ~64 active features per letter, known features (15680, 28339, 1050, 25666) not all zero |

Then compare `03_sae_evo2_7b_262k.json` with `03_sae_evo2_7b.json`. Arc's SAE
notebook uses `evo2_7b_262k`. If the SAE rebuilds `evo2_7b` activations about as
well, we use `evo2_7b` for everything; if it is clearly worse, we use
`evo2_7b_262k` for both scoring and features. Either way scoring and features
must come from the same model in later phases.

## Known differences from Arc's setup (write these in the paper)

- Light install: without Transformer Engine, Evo 2 7B falls back from FP8 to
  bfloat16 input projections. Tiny numeric differences are expected.
- Arc's BRCA1 notebook used `evo2_1b_base`; we use 7B. So 0.73 is a floor, not
  an exact target.
- SAE encoding uses BatchTopK over the whole input, exactly as in Arc's notebook:
  a letter's features depend slightly on the rest of the window.

## After the run

Commit the small JSON summaries (they are allowed by `.gitignore`):

```bash
git add results/summaries/*.json && git commit -m "Phase 0 results on <GPU name>" && git push
```

Send me the three JSON files (or paste them) and we read them together before Phase 1.
