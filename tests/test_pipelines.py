import numpy as np
import pandas as pd
import pytest

from evo2_audit.pipelines import brca1_auroc, score_variants

CHROM = "ACGT" * 5000


class FakeRunner:
    """Scores a sequence by its fraction of 'T' letters (stand-in for Evo 2)."""

    def __init__(self):
        self.calls = []

    def score(self, seqs, batch_size=1):
        self.calls.append(len(seqs))
        return np.array([s.count("T") / len(s) for s in seqs])


def test_score_variants_shares_reference_windows():
    # two variants at the same position share one reference window
    df = pd.DataFrame({"pos": [10_001, 10_001, 12_002], "ref": ["A", "A", "C"],
                       "alt": ["T", "G", "A"], "class": ["LOF", "FUNC/INT", "FUNC/INT"]})
    runner = FakeRunner()
    out = score_variants(df, CHROM, runner, window=1000)
    assert runner.calls == [2, 3]
    # A->T adds one T: delta = +1/1000; A->G: 0; C->A: 0
    assert out["evo2_delta_score"].tolist() == pytest.approx([1 / 1000, 0, 0])


def test_brca1_auroc_direction():
    df = pd.DataFrame({"class": ["LOF", "LOF", "FUNC/INT", "FUNC/INT"],
                       "evo2_delta_score": [-0.01, -0.02, 0.0, 0.001]})
    assert brca1_auroc(df) == 1.0  # more negative delta -> LOF
