"""Phase 1a: reliable ClinVar single-letter variants on GRCh38 (no GPU needed).

Keeps: SNVs on chr1-22, X, Y; CLNSIG pathogenic / likely pathogenic (label P) or
benign / likely benign (label B), no conflicts; review status >= 2 stars
(multiple submitters with no conflicts, expert panel, practice guideline).
Each variant gets one consequence category: the most severe of ClinVar's own
molecular-consequence (MC) terms.

    python scripts/10_build_clinvar.py            # downloads ~200 MB from NCBI
Outputs: data/processed/clinvar_snv_2star.csv.gz, results/phase1/clinvar_counts_by_consequence.csv
"""

import gzip
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"
RAW = Path("data/raw/clinvar/clinvar_GRCh38.vcf.gz")
OUT = Path("data/processed/clinvar_snv_2star.csv.gz")

KEEP_SIG = {"Pathogenic": "P", "Likely_pathogenic": "P", "Pathogenic/Likely_pathogenic": "P",
            "Benign": "B", "Likely_benign": "B", "Benign/Likely_benign": "B"}
STARS = {"practice_guideline": 4, "reviewed_by_expert_panel": 3,
         "criteria_provided,_multiple_submitters,_no_conflicts": 2}
CHROMS = {str(i) for i in range(1, 23)} | {"X", "Y"}
# most severe first; ClinVar writes stop-gained as "nonsense"
PRIORITY = [
    ("nonsense", "nonsense"), ("stop_gained", "nonsense"), ("start_lost", "start_lost"),
    ("initiator_codon_variant", "start_lost"), ("stop_lost", "stop_lost"),
    ("splice_donor_variant", "splice_site"), ("splice_acceptor_variant", "splice_site"),
    ("missense_variant", "missense"), ("synonymous_variant", "synonymous"),
    ("5_prime_UTR_variant", "utr5"), ("3_prime_UTR_variant", "utr3"), ("intron_variant", "intronic"),
    ("non-coding_transcript_variant", "noncoding_transcript"),
    ("genic_upstream_transcript_variant", "upstream"), ("genic_downstream_transcript_variant", "downstream"),
]


def consequence(mc: str) -> str:
    terms = {x.split("|")[1] for x in mc.split(",") if "|" in x}
    return next((cat for term, cat in PRIORITY if term in terms), "none")


def parse(path: Path) -> tuple[pd.DataFrame, str]:
    rows, file_date = [], "unknown"
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                if line.startswith("##fileDate"):
                    file_date = line.strip().split("=")[1]
                continue
            chrom, pos, vid, ref, alt, _, _, info = line.rstrip("\n").split("\t")[:8]
            if chrom not in CHROMS or len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            d = dict(kv.split("=", 1) for kv in info.split(";") if "=" in kv)
            sig, rev = d.get("CLNSIG"), d.get("CLNREVSTAT")
            if sig not in KEEP_SIG or rev not in STARS:
                continue
            mc = d.get("MC", "")
            gene = d.get("GENEINFO", "").split("|")[0].split(":")[0]
            rows.append((chrom, int(pos), ref, alt, vid, gene, KEEP_SIG[sig], sig, STARS[rev], consequence(mc), mc))
    cols = ["chrom", "pos", "ref", "alt", "clinvar_id", "gene", "label", "clnsig", "stars", "consequence", "mc_raw"]
    return pd.DataFrame(rows, columns=cols), file_date


def main():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        print("Downloading ClinVar ...", flush=True)
        urllib.request.urlretrieve(URL, RAW)
    df, file_date = parse(RAW)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    tab = pd.crosstab(df.consequence, df.label).rename(columns={"B": "benign", "P": "pathogenic"})
    tab["total"] = tab.sum(axis=1)
    tab["pct_pathogenic"] = (100 * tab.pathogenic / tab.total).round(1)
    Path("results/phase1").mkdir(parents=True, exist_ok=True)
    tab.sort_values("total", ascending=False).to_csv("results/phase1/clinvar_counts_by_consequence.csv")
    print(f"ClinVar {file_date}: kept {len(df)} variants -> {OUT}")
    print(tab.sort_values("total", ascending=False).to_string())


if __name__ == "__main__":
    main()
