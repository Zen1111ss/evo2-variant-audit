"""BRCA1 saturation genome editing data (Findlay et al. 2018, Nature).

Lab-measured effects of ~3,900 single-letter changes in BRCA1. Each variant has
a class: FUNC (works), INT (intermediate) or LOF (loss of function, i.e. broken).
Arc's notebook merges FUNC and INT into one class, FUNC/INT, and asks whether
Evo 2's score separates LOF from FUNC/INT. We do the same.

Positions are hg19 / GRCh37.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FINDLAY_COLUMNS = {
    "chromosome": "chrom",
    "position (hg19)": "pos",
    "reference": "ref",
    "alt": "alt",
    "function.score.mean": "score",
    "func.class": "class",
}


def load_findlay(xlsx_path: str | Path) -> pd.DataFrame:
    """Load the Findlay supplementary table exactly as Arc's notebook does."""
    df = pd.read_excel(xlsx_path, header=2)
    missing = [c for c in FINDLAY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"unexpected file layout, missing columns: {missing}")
    df = df[list(FINDLAY_COLUMNS)].rename(columns=FINDLAY_COLUMNS)
    df["class"] = df["class"].replace(["FUNC", "INT"], "FUNC/INT")
    df["pos"] = df["pos"].astype(int)
    return df.reset_index(drop=True)
