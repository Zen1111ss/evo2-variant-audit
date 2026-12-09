"""Build the DNA windows that Evo 2 scores.

For each single-letter variant (SNV) we cut a window of DNA around it from the
reference chromosome, then make a copy with the one letter swapped. Evo 2 scores
both, and the difference is the variant's score.

The window logic copies Arc Institute's BRCA1 notebook exactly
(notebooks/brca1/brca1_zero_shot_vep.ipynb), so our numbers are comparable.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

VALID_BASES = set("ACGTN")


def load_chromosome(fasta_path: str | Path, uppercase: bool = True) -> str:
    """Read the first record of a (optionally gzipped) FASTA file as one string.

    Many genome FASTA files (e.g. UCSC hg38) write repeats in lowercase. Evo 2's
    tokenizer works letter by letter, so 'a' and 'A' would be different tokens.
    We uppercase by default. (The GRCh37 chr17 file used for BRCA1 is already
    all uppercase, so this changes nothing for the reproduction.)
    """
    path = Path(fasta_path)
    opener = gzip.open if path.suffix == ".gz" else open
    parts: list[str] = []
    with opener(path, "rt") as handle:
        header = handle.readline()
        if not header.startswith(">"):
            raise ValueError(f"{path} does not look like FASTA (no '>' header)")
        for line in handle:
            if line.startswith(">"):
                break  # only the first record
            parts.append(line.strip())
    seq = "".join(parts)
    return seq.upper() if uppercase else seq


@dataclass(frozen=True)
class VariantWindow:
    ref_seq: str
    var_seq: str
    variant_index: int  # where the changed letter sits inside the window (0-based)
    window_start: int   # window start on the chromosome (0-based)


def variant_window(chrom_seq: str, pos: int, ref: str, alt: str, window: int = 8192) -> VariantWindow:
    """Reference and variant windows around a 1-based position `pos`.

    Same rules as Arc's notebook: the variant sits at index window//2 unless the
    chromosome edge cuts the window short. Raises if the reference letter in the
    genome does not match `ref` (a wrong genome build is the usual cause).
    """
    if len(ref) != 1 or len(alt) != 1:
        raise ValueError(f"only single-letter variants are supported, got {ref}>{alt}")
    if ref == alt:
        raise ValueError(f"ref and alt are the same letter ({ref})")
    if alt.upper() not in VALID_BASES:
        raise ValueError(f"alt must be one of A/C/G/T/N, got {alt!r}")

    p = pos - 1  # 1-based -> 0-based
    if not 0 <= p < len(chrom_seq):
        raise ValueError(f"position {pos} is outside the chromosome (length {len(chrom_seq)})")

    start = max(0, p - window // 2)
    end = min(len(chrom_seq), p + window // 2)
    ref_seq = chrom_seq[start:end]
    idx = min(window // 2, p)
    if ref_seq[idx] != ref:
        raise ValueError(
            f"reference mismatch at {pos}: genome has {ref_seq[idx]!r}, table says {ref!r}. "
            "Check the genome build (BRCA1 data is hg19/GRCh37)."
        )
    var_seq = ref_seq[:idx] + alt + ref_seq[idx + 1:]
    return VariantWindow(ref_seq, var_seq, idx, start)
