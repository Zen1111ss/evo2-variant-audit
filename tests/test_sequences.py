import gzip

import pytest

from evo2_audit.sequences import load_chromosome, variant_window

CHROM = ("ACGT" * 5000)  # 20,000 letters, position p (0-based) has letter "ACGT"[p % 4]


def letter(pos1):
    return "ACGT"[(pos1 - 1) % 4]


def test_middle_of_chromosome():
    pos = 10_001
    w = variant_window(CHROM, pos, letter(pos), "T" if letter(pos) != "T" else "A", window=8192)
    assert len(w.ref_seq) == len(w.var_seq) == 8192
    assert w.variant_index == 4096
    assert w.ref_seq[w.variant_index] == letter(pos)
    diffs = [i for i, (a, b) in enumerate(zip(w.ref_seq, w.var_seq)) if a != b]
    assert diffs == [4096]
    assert w.window_start == pos - 1 - 4096


def test_near_start_edge_matches_notebook_rule():
    pos = 100  # window is cut at the chromosome start
    w = variant_window(CHROM, pos, letter(pos), "N", window=8192)
    assert w.window_start == 0
    assert w.variant_index == pos - 1
    assert len(w.ref_seq) == pos - 1 + 4096


def test_near_end_edge():
    pos = len(CHROM) - 10
    w = variant_window(CHROM, pos, letter(pos), "N", window=8192)
    assert w.variant_index == 4096
    assert w.ref_seq[w.variant_index] == letter(pos)


def test_reference_mismatch_raises():
    pos = 5000
    wrong = "A" if letter(pos) != "A" else "C"
    with pytest.raises(ValueError, match="reference mismatch"):
        variant_window(CHROM, pos, wrong, "G")


@pytest.mark.parametrize("ref,alt", [("A", "A"), ("AC", "G"), ("A", "X")])
def test_bad_alleles(ref, alt):
    with pytest.raises(ValueError):
        variant_window(CHROM, 1, ref, alt)


def test_load_chromosome_gz_and_uppercase(tmp_path):
    p = tmp_path / "x.fa.gz"
    with gzip.open(p, "wt") as f:
        f.write(">chrX test\nacgt\nNNAC\n>second\nGGGG\n")
    assert load_chromosome(p) == "ACGTNNAC"
    assert load_chromosome(p, uppercase=False) == "acgtNNAC"
