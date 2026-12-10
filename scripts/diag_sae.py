"""Diagnose why the Goodfire SAE reconstructs layer-26 activations poorly.

Phase 0 gave fraction-variance-explained (FVE) of -1280 on evo2_7b and -61 on
evo2_7b_262k, while the paper's known features still fire. Two suspects:
  1. Wrong model checkpoint: the SAE may have been trained on another 7B
     checkpoint (e.g. evo2_7b_base). 262k already fits far better than 7b.
  2. Activation scaling: Arc's notebook has a commented-out
     ACTIVATION_SCALING_CONSTANT = 2.742088556289673.
Result (diag_sae.json): neither fixes it. diag_sae2.py then found the real
cause: huge activations on the first ~8 letters. With SKIP_FIRST = 16 letters
dropped (now the default here), this script compares checkpoints fairly.

    python scripts/diag_sae.py --models evo2_7b evo2_7b_262k evo2_7b_base --out results/summaries/diag_sae_skip16.json
"""

import argparse
import gc
import json
from pathlib import Path

import torch

from evo2_audit.brca1 import load_findlay
from evo2_audit.model import Evo2Runner
from evo2_audit.runinfo import write_json
from evo2_audit.sae import KNOWN_FEATURES, SKIP_FIRST, load_sae
from evo2_audit.sequences import load_chromosome, variant_window

C = 2.742088556289673
EXAMPLE = Path("data/reference/sae_notebook_example_chr17_1kb.txt")
DATA = Path("data/raw/brca1")


def stats(x, sae):
    f = sae.encode(x)
    xh = sae.decode(f)
    err = (x - xh).pow(2).sum()
    centered = (x - x.mean(0, keepdim=True)).pow(2).sum()
    return {
        "fve_centered": round(float(1 - err / centered), 4),
        "rel_err_uncentered": round(float(err / x.pow(2).sum()), 4),
        "cos_x_xhat": round(float(torch.nn.functional.cosine_similarity(x, xh, dim=1).mean()), 4),
        "known_max": {str(k): round(float(f[:, k].max()), 2) for k in KNOWN_FEATURES},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["evo2_7b", "evo2_7b_262k", "evo2_7b_base"])
    ap.add_argument("--skip-first", type=int, default=SKIP_FIRST)
    ap.add_argument("--out", default="results/summaries/diag_sae.json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    seqs = {"arc_example_1kb": "".join(l.strip() for l in EXAMPLE.read_text().splitlines() if not l.startswith("#"))}
    df = load_findlay(DATA / "41586_2018_461_MOESM3_ESM.xlsx")
    chrom = load_chromosome(DATA / "GRCh37.p13_chr17.fna.gz")
    r = df.iloc[0]
    seqs["brca1_window_8kb"] = variant_window(chrom, int(r.pos), r.ref, r.alt, 8192).ref_seq

    sae = None
    report = {}
    for m in args.models:
        runner = Evo2Runner(m)
        if sae is None:
            sae = load_sae(device=runner.device, dtype=torch.float32)
        report[m] = {}
        for name, s in seqs.items():
            x = runner.layer_activations(s, "blocks.26").float()[args.skip_first:]
            row = {
                "act_norm_per_letter": round(float(x.norm(dim=1).mean()), 2),
                "mean_vector_norm": round(float(x.mean(0).norm()), 2),
                "max_abs_value": round(float(x.abs().max()), 2),
            }
            for label, scale in [("raw", 1.0), ("times_C", C), ("divided_by_C", 1 / C)]:
                row[label] = stats(x * scale, sae)
            report[m][name] = row
            print(m, name, json.dumps(row), flush=True)
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    print("Saved", write_json(report, args.out))


if __name__ == "__main__":
    main()
