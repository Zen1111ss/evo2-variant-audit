"""Runs only after scripts/download_brca1.sh: checks every BRCA1 variant against the genome."""

from pathlib import Path

import pytest

from evo2_audit.brca1 import load_findlay
from evo2_audit.sequences import load_chromosome, variant_window

DATA = Path(__file__).resolve().parents[1] / "data/raw/brca1"
pytestmark = pytest.mark.skipif(not (DATA / "GRCh37.p13_chr17.fna.gz").exists(), reason="BRCA1 data not downloaded")


def test_all_variants_match_hg19_chr17():
    df = load_findlay(DATA / "41586_2018_461_MOESM3_ESM.xlsx")
    assert len(df) == 3893
    assert set(df["class"]) == {"FUNC/INT", "LOF"}
    chrom = load_chromosome(DATA / "GRCh37.p13_chr17.fna.gz")
    refs = set()
    for row in df.itertuples(index=False):
        w = variant_window(chrom, row.pos, row.ref, row.alt, 8192)
        assert len(w.ref_seq) == 8192
        refs.add(w.ref_seq)
    assert len(refs) == 1326  # Arc's notebook: 1326 reference windows
