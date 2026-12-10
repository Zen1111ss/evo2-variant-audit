"""Phase 0 pipelines. Each takes a `runner` (Evo2Runner or a fake for tests)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .metrics import auroc
from .sequences import variant_window


def score_variants(df: pd.DataFrame, chrom_seq: str, runner, window: int = 8192, batch_size: int = 1) -> pd.DataFrame:
    """Add `evo2_delta_score` = score(variant window) - score(reference window).

    Like Arc's notebook, each distinct reference window is scored once and
    shared by the (up to 3) variants at that position.
    """
    ref_seqs: list[str] = []
    ref_index: dict[str, int] = {}
    ref_idx_per_variant, var_seqs = [], []
    for row in df.itertuples(index=False):
        w = variant_window(chrom_seq, int(row.pos), row.ref, row.alt, window)
        if w.ref_seq not in ref_index:
            ref_index[w.ref_seq] = len(ref_seqs)
            ref_seqs.append(w.ref_seq)
        ref_idx_per_variant.append(ref_index[w.ref_seq])
        var_seqs.append(w.var_seq)

    print(f"Scoring {len(ref_seqs)} reference windows and {len(var_seqs)} variant windows...", flush=True)
    t0 = time.time()
    ref_scores = runner.score(ref_seqs, batch_size=batch_size)
    var_scores = runner.score(var_seqs, batch_size=batch_size)
    print(f"Scoring took {time.time() - t0:.0f} s", flush=True)

    out = df.copy()
    out["evo2_ref_ll"] = np.asarray(ref_scores)[ref_idx_per_variant]
    out["evo2_var_ll"] = np.asarray(var_scores)
    out["evo2_delta_score"] = out["evo2_var_ll"] - out["evo2_ref_ll"]
    return out


def brca1_auroc(scored: pd.DataFrame) -> float:
    """AUROC for LOF vs FUNC/INT. Lower delta = more damaging, so negate it."""
    return auroc(scored["class"] == "LOF", -scored["evo2_delta_score"])


def sae_report(acts, sae, known_features: dict[int, str], top_n: int = 10, skip_first: int | None = None) -> dict:
    """Encode one sequence's layer activations and summarise.

    acts: (length, 4096) tensor from layer 26.
    Returns reconstruction quality, sparsity, the strongest features overall,
    and how strongly each known feature fired.
    """
    import torch

    from .sae import SKIP_FIRST, fraction_variance_explained

    skip = SKIP_FIRST if skip_first is None else skip_first
    with torch.no_grad():
        x = acts[skip:].to(sae.W.device, sae.W.dtype)
        f = sae.encode(x)
        x_hat = sae.decode(f)
    f32 = f.float()
    active_per_letter = (f32 > 0).sum(dim=1).float()
    total_by_feature = f32.sum(dim=0)
    top = torch.topk(total_by_feature, top_n)
    return {
        "length": int(acts.shape[0]),
        "skipped_first": skip,
        "fraction_variance_explained": round(fraction_variance_explained(x, x_hat), 4),
        "mean_active_features_per_letter": round(float(active_per_letter.mean()), 2),
        "top_features_by_total_activation": [
            {"feature": int(i), "total": round(float(v), 3)} for v, i in zip(top.values, top.indices)
        ],
        "known_features_max_activation": {
            f"{fid} ({name})": round(float(f32[:, fid].max()), 3) for fid, name in known_features.items()
        },
    }


def variant_feature_shift(acts_ref, acts_var, sae, variant_index: int, top_n: int = 10,
                          skip_first: int | None = None) -> list[dict]:
    """Features whose activation changes most at the variant letter (var - ref).

    This is the Phase 2 idea in miniature: which internal features does one
    letter change switch on or off?
    """
    import torch

    from .sae import SKIP_FIRST, encode_sequence

    skip = SKIP_FIRST if skip_first is None else skip_first
    if variant_index < skip:
        raise ValueError(f"variant at window position {variant_index} is inside the skipped first {skip} letters")
    with torch.no_grad():
        f_ref = encode_sequence(sae, acts_ref, skip).float()[variant_index - skip]
        f_var = encode_sequence(sae, acts_var, skip).float()[variant_index - skip]
    diff = f_var - f_ref
    order = torch.argsort(diff.abs(), descending=True)[:top_n]
    return [
        {"feature": int(i), "ref": round(float(f_ref[i]), 3), "var": round(float(f_var[i]), 3),
         "change": round(float(diff[i]), 3)}
        for i in order if float(diff[i].abs()) > 0
    ]
