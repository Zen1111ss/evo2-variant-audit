#!/usr/bin/env bash
# Download the two files Arc's BRCA1 notebook uses, and check they are intact.
#   - Findlay et al. 2018 supplementary table (BRCA1 variant effects, hg19)
#   - Human chromosome 17, GRCh37.p13 (NCBI RefSeq NC_000017.10)
# Both are hosted in the ArcInstitute/evo2 GitHub repo (commit pinned below).
set -euo pipefail

COMMIT="53f195997257c56c00e5ef8d33a54f5baad143a6"
BASE="https://raw.githubusercontent.com/ArcInstitute/evo2/${COMMIT}/notebooks/brca1"
OUT="data/raw/brca1"
mkdir -p "${OUT}"

fetch() {
  local name="$1" sha="$2"
  if [ ! -f "${OUT}/${name}" ]; then
    echo "Downloading ${name}..."
    curl -fL --retry 3 -o "${OUT}/${name}" "${BASE}/${name}"
  fi
  echo "${sha}  ${OUT}/${name}" | sha256sum -c -
}

fetch 41586_2018_461_MOESM3_ESM.xlsx 0100fc651b6ec6015f02a5813660afdcf9cf3969790992104e99e74f7348d0fd
fetch GRCh37.p13_chr17.fna.gz        d50b4616790d7352c5025bcf9070a4de4f76bab41c6d2dcd504382c67c5534fb

echo "BRCA1 data ready in ${OUT}/"
