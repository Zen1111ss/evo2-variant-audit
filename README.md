# evo2-variant-audit

**Why does a DNA foundation model call a disease-causing variant harmless?**

This project audits how [Evo 2](https://doi.org/10.1038/s41586-026-10176-5), a genomic
language model, scores human genetic variants. It looks *inside* the model with sparse
autoencoders (SAEs) to find which internal features drive its wrong predictions, tests
whether switching those features off fixes them, and turns the result into a
per-prediction **reliability flag**.

> Status: Phase 0 code ready to run on a GPU (see [docs/phase0.md](docs/phase0.md)). Nothing here is ready for clinical use.

## Plan

| Phase | Goal | Output |
|---|---|---|
| 0 | Run Evo 2 and the public SAE | Scoring and feature-extraction pipeline |
| 1 | Reproduce known failures | Benchmark of variants the model gets wrong, vs. simple baselines |
| 2 | Find candidate shortcut features | Features more active in wrong calls, and the layer where they appear |
| 3 | Test cause | Feature ablation and steering experiments |
| 4 | Reliability flag | Open-source tool + preprint |

## Repository layout

```
configs/     run settings (model, layers, window size, paths)
data/        how to obtain each dataset (data itself is not committed)
docs/        run guides and notes
notebooks/   exploration
results/     outputs (bulky files ignored by git)
scripts/     command-line entry points and cluster job files
src/evo2_audit/  library code
tests/       tests that run without a GPU
```

## Setup

```bash
git clone https://github.com/Zen1111ss/evo2-variant-audit.git
cd evo2-variant-audit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Running Evo 2 itself needs an Ampere-or-newer NVIDIA GPU and the
[Evo 2 package](https://github.com/ArcInstitute/evo2). Full cluster guide:
[docs/phase0.md](docs/phase0.md).

```bash
bash scripts/setup_env.sh && conda activate evo2
bash scripts/download_brca1.sh
python scripts/01_smoke_test.py --model evo2_7b           # does it run?
python scripts/02_brca1_zero_shot.py --model evo2_7b      # reproduce Arc's BRCA1 result
python scripts/03_sae_features.py --model evo2_7b_262k    # Goodfire SAE features
```

## Acknowledgements

Builds on Evo 2 (Arc Institute) and the public Evo 2 sparse autoencoder released by
Goodfire and Arc Institute.

## Licence

MIT, see [LICENSE](LICENSE).
