# Data

Data files are **not** committed (see `.gitignore`). Record here, for every dataset,
where it came from, which release, and the date it was downloaded.

| Dataset | Source | Release / date | Used for |
|---|---|---|---|
| Reference genome GRCh38 | UCSC / Ensembl | — | DNA windows around variants |
| ClinVar | NCBI | — | Variant labels (keep ≥ 2-star review status) |
| BRCA1 saturation genome editing | Findlay et al. 2018 (Nature), Supp. Table via ArcInstitute/evo2 @53f1959 | `scripts/download_brca1.sh`, SHA-256 checked | Lab-measured variant effects (Phase 0 reproduction) |
| Chromosome 17, GRCh37.p13 (NC_000017.10) | NCBI RefSeq via ArcInstitute/evo2 @53f1959 | `scripts/download_brca1.sh`, SHA-256 checked | DNA windows for BRCA1 (hg19 positions) |
| Mitochondrial tRNA variants | MITOMAP | — | Known failure set |

`reference/sae_notebook_example_chr17_1kb.txt` (committed, 1 kb) is the human chr17 example from Arc's SAE notebook, used as a sanity check.
