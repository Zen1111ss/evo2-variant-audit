"""Second SAE diagnostic: are a few huge-activation positions breaking reconstruction?

diag_sae.py showed max |activation| ~ 800 while a typical letter's vector norm is
~ 23, and much worse FVE on a short sequence than on a long one. Hypothesis: the
first positions of every sequence carry massive activations (an "attention sink"),
the SAE was trained without them, and with BatchTopK they also steal feature slots.

This script:
  - lists where the largest-norm positions are,
  - re-encodes after dropping the first N positions (N = 0, 1, 4, 16, 64, 256),
  - also tries plain per-letter TopK (exactly k per letter) instead of BatchTopK.

    python scripts/diag_sae2.py --model evo2_7b_262k
"""

import argparse
import json
from pathlib import Path

import torch

from evo2_audit.brca1 import load_findlay
from evo2_audit.model import Evo2Runner
from evo2_audit.runinfo import write_json
from evo2_audit.sae import KNOWN_FEATURES, load_sae
from evo2_audit.sequences import load_chromosome, variant_window

EXAMPLE = Path("data/reference/sae_notebook_example_chr17_1kb.txt")
DATA = Path("data/raw/brca1")


def per_letter_topk(sae, x):
    f = torch.relu(sae.encoder_pre(x))
    top = torch.topk(f, sae.k, dim=-1)
    return torch.zeros_like(f).scatter(-1, top.indices, top.values)


def metrics(x, f, sae):
    xh = sae.decode(f)
    err = (x - xh).pow(2).sum()
    return {
        "fve": round(float(1 - err / (x - x.mean(0)).pow(2).sum()), 4),
        "median_cos": round(float(torch.nn.functional.cosine_similarity(x, xh, dim=1).median()), 4),
        "known_max": {str(k): round(float(f[:, k].max()), 2) for k in KNOWN_FEATURES},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="evo2_7b_262k")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    seqs = {"arc_example_1kb": "".join(l.strip() for l in EXAMPLE.read_text().splitlines() if not l.startswith("#"))}
    df = load_findlay(DATA / "41586_2018_461_MOESM3_ESM.xlsx")
    chrom = load_chromosome(DATA / "GRCh37.p13_chr17.fna.gz")
    r = df.iloc[0]
    seqs["brca1_window_8kb"] = variant_window(chrom, int(r.pos), r.ref, r.alt, 8192).ref_seq

    runner = Evo2Runner(args.model)
    sae = load_sae(device=runner.device, dtype=torch.float32)
    report = {"model": args.model}
    for name, s in seqs.items():
        x = runner.layer_activations(s, "blocks.26").float()
        norms = x.norm(dim=1)
        top = torch.topk(norms, 8)
        row = {
            "median_norm": round(float(norms.median()), 2),
            "largest_norm_positions": [[int(i), round(float(v), 1)] for v, i in zip(top.values, top.indices)],
            "n_positions_norm_over_100": int((norms > 100).sum()),
        }
        for n in (0, 1, 4, 16, 64, 256):
            xs = x[n:]
            row[f"drop_first_{n}"] = {
                "batch_topk": metrics(xs, sae.encode(xs), sae),
                "per_letter_topk": metrics(xs, per_letter_topk(sae, xs), sae),
            }
        report[name] = row
        print(name, json.dumps(row), flush=True)

    out = args.out or f"results/summaries/diag_sae2_{args.model}.json"
    print("Saved", write_json(report, out))


if __name__ == "__main__":
    main()
