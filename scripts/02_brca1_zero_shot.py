"""Step 2: reproduce Arc's zero-shot BRCA1 variant effect prediction.

For every BRCA1 single-letter variant from Findlay et al. 2018, score an 8,192-
letter window with and without the change; delta = variant - reference. Then ask
how well -delta separates broken (LOF) from working (FUNC/INT) variants (AUROC).

Reference point: Arc's notebook reports AUROC 0.73 with the small evo2_1b_base
model. The 7B model should do at least about as well; if you get ~0.5, something
is wrong (genome build, window, or install).

    python scripts/02_brca1_zero_shot.py --model evo2_7b              # full run
    python scripts/02_brca1_zero_shot.py --model evo2_7b --limit 60   # quick check
"""

import argparse
import time
from pathlib import Path

from evo2_audit.brca1 import load_findlay
from evo2_audit.pipelines import brca1_auroc, score_variants
from evo2_audit.runinfo import run_info, write_json
from evo2_audit.sequences import load_chromosome

DATA = Path("data/raw/brca1")


def plot(scored, auc, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(5, 2.2))
    for i, cls in enumerate(["FUNC/INT", "LOF"]):
        x = scored.loc[scored["class"] == cls, "evo2_delta_score"].to_numpy()
        y = i + np.random.default_rng(0).uniform(-0.3, 0.3, len(x))
        ax.scatter(x, y, s=2, alpha=0.5, color="#777777" if i == 0 else "#c0392b")
        ax.plot([np.median(x)] * 2, [i - 0.4, i + 0.4], color="k", lw=2)
    ax.set_yticks([0, 1], ["FUNC/INT", "LOF"])
    ax.set_xlabel("Evo 2 delta log-likelihood (variant - reference)")
    ax.set_title(f"BRCA1 zero-shot, AUROC {auc:.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="evo2_7b")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="score only N variants (quick test)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    df = load_findlay(DATA / "41586_2018_461_MOESM3_ESM.xlsx")
    chrom17 = load_chromosome(DATA / "GRCh37.p13_chr17.fna.gz")
    if args.limit:
        # keep both classes in a small test: take evenly spaced rows
        df = df.iloc[:: max(1, len(df) // args.limit)].head(args.limit).reset_index(drop=True)
    print(f"{len(df)} variants: {df['class'].value_counts().to_dict()}")

    from evo2_audit.model import Evo2Runner

    t0 = time.time()
    runner = Evo2Runner(args.model)
    scored = score_variants(df, chrom17, runner, window=args.window, batch_size=args.batch_size)
    auc = brca1_auroc(scored)
    print(f"\nZero-shot AUROC ({args.model}, n={len(scored)}): {auc:.3f}   [Arc notebook, evo2_1b_base: 0.73]")

    tag = f"{args.model}" + (f"_limit{args.limit}" if args.limit else "")
    out_dir = Path(args.out) / "brca1"
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / f"brca1_scores_{tag}.csv", index=False)
    plot(scored, auc, out_dir / f"brca1_delta_{tag}.png")
    summary = {
        "step": "02_brca1_zero_shot", "model": args.model, "window": args.window,
        "n_variants": len(scored), "n_lof": int((scored["class"] == "LOF").sum()),
        "auroc": round(auc, 4), "reference_auroc_arc_1b": 0.73,
        "median_delta": scored.groupby("class")["evo2_delta_score"].median().to_dict(),
        "total_seconds": round(time.time() - t0), "run_info": run_info(),
    }
    print("Saved", write_json(summary, Path(args.out) / "summaries" / f"02_brca1_{tag}.json"))


if __name__ == "__main__":
    main()
