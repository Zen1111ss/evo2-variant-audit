"""Step 3: load the Goodfire layer-26 SAE and extract features for a few sequences.

Three checks, in order of importance:
  1. Reconstruction: does the SAE rebuild layer-26 activations well (fraction of
     variance explained near 1)? If not, we hooked the wrong layer or model and
     nothing downstream can be trusted.
  2. Sparsity: about 64 active features per DNA letter on average (k = 64).
  3. Known features: on Arc's 1 kb human example, the paper's exon/intron/coding
     features (15680, 28339, 1050, 25666) should fire somewhere.
Then, as a first taste of Phase 2: for a few broken (LOF) BRCA1 variants, which
features change most at the changed letter?

Arc's SAE notebook uses evo2_7b_262k. Run once with that and once with evo2_7b;
if both reconstruct well, we can use one model for the whole project.

    python scripts/03_sae_features.py --model evo2_7b_262k
    python scripts/03_sae_features.py --model evo2_7b
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from evo2_audit.brca1 import load_findlay
from evo2_audit.model import Evo2Runner
from evo2_audit.pipelines import sae_report, variant_feature_shift
from evo2_audit.runinfo import run_info, write_json
from evo2_audit.sae import KNOWN_FEATURES, SKIP_FIRST, encode_sequence, load_sae
from evo2_audit.sequences import load_chromosome, variant_window

DATA = Path("data/raw/brca1")
EXAMPLE = Path("data/reference/sae_notebook_example_chr17_1kb.txt")


def read_example() -> str:
    return "".join(l.strip() for l in EXAMPLE.read_text().splitlines() if not l.startswith("#"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="evo2_7b_262k")
    ap.add_argument("--n-variants", type=int, default=3)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--sae-path", default=None, help="local SAE .pt (default: Hugging Face cache/download)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    runner = Evo2Runner(args.model)
    sae = load_sae(args.sae_path, device=runner.device, dtype=torch.bfloat16)
    print(f"SAE loaded: {sae.d_in} -> {sae.d_hidden} features, k={sae.k}")

    report = {"step": "03_sae_features", "model": args.model, "sequences": {}, "variants": []}

    # 1-3: the notebook's 1 kb example
    seq = read_example()
    acts = runner.layer_activations(seq, "blocks.26")
    r = sae_report(acts, sae, KNOWN_FEATURES)
    report["sequences"]["arc_example_chr17_1kb"] = r
    print("\nArc 1 kb example:", r)

    # A few LOF BRCA1 variants: features that change at the variant letter
    df = load_findlay(DATA / "41586_2018_461_MOESM3_ESM.xlsx")
    chrom17 = load_chromosome(DATA / "GRCh37.p13_chr17.fna.gz")
    lof = df[df["class"] == "LOF"].sort_values("score").head(args.n_variants)
    feature_dump = {}
    for row in lof.itertuples(index=False):
        w = variant_window(chrom17, row.pos, row.ref, row.alt, args.window)
        a_ref = runner.layer_activations(w.ref_seq, "blocks.26")
        a_var = runner.layer_activations(w.var_seq, "blocks.26")
        name = f"chr17:{row.pos}{row.ref}>{row.alt}"
        ref_summary = sae_report(a_ref, sae, KNOWN_FEATURES)
        shift = variant_feature_shift(a_ref, a_var, sae, w.variant_index)
        report["variants"].append({
            "variant": name, "sge_score": float(row.score),
            "ref_window_fve": ref_summary["fraction_variance_explained"],
            "ref_window_active_per_letter": ref_summary["mean_active_features_per_letter"],
            "top_feature_changes_at_variant": shift,
        })
        print(f"\n{name} (SGE score {row.score:.2f}) top changes:", shift[:5])
        # keep a small slice around the variant (+-50 letters) as dense arrays for later plots
        c = w.variant_index - SKIP_FIRST
        lo, hi = max(0, c - 50), c + 51
        feature_dump[name + "|ref"] = encode_sequence(sae, a_ref)[lo:hi].float().cpu().numpy()
        feature_dump[name + "|var"] = encode_sequence(sae, a_var)[lo:hi].float().cpu().numpy()

    fves = [report["sequences"]["arc_example_chr17_1kb"]["fraction_variance_explained"]] + [
        v["ref_window_fve"] for v in report["variants"]]
    report["checks"] = {
        "min_fraction_variance_explained": min(fves),
        # 0.5 is my rule of thumb, not a published number: a wrong layer/model
        # usually reconstructs far worse. Compare the two models' values too.
        "fve_above_0.5_rule_of_thumb": min(fves) > 0.5,
        "sparsity_near_k": 30 <= r["mean_active_features_per_letter"] <= 130,
        "known_features_fire": sum(v > 0 for v in r["known_features_max_activation"].values()),
    }
    report["run_info"] = run_info()
    print("\nChecks:", report["checks"])

    out = Path(args.out)
    print("Saved", write_json(report, out / "summaries" / f"03_sae_{args.model}.json"))
    (out / "sae").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "sae" / f"variant_features_{args.model}.npz", **feature_dump)


if __name__ == "__main__":
    main()
