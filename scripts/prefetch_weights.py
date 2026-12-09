"""Download model weights on a LOGIN node (which has internet) before running jobs.

Many clusters' GPU nodes have no internet. Run this once where you do have it,
with the same HF_HOME the job will use; then jobs run with HF_HUB_OFFLINE=1.

    export HF_HOME=/path/on/scratch/hf_cache
    python scripts/prefetch_weights.py --models evo2_7b evo2_7b_262k

Sizes: each 7B checkpoint ~ 14 GB (downloaded as shards, merged into one .pt
by Evo 2 on first load), the SAE 537 MB.
"""

import argparse

from huggingface_hub import hf_hub_download, snapshot_download

from evo2_audit.sae import SAE_FILE, SAE_REPO

HF_REPOS = {"evo2_7b": "arcinstitute/evo2_7b", "evo2_7b_262k": "arcinstitute/evo2_7b_262k",
            "evo2_7b_base": "arcinstitute/evo2_7b_base", "evo2_1b_base": "arcinstitute/evo2_1b_base"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["evo2_7b", "evo2_7b_262k"], choices=sorted(HF_REPOS))
    args = ap.parse_args()
    for m in args.models:
        print(f"Downloading {m} ...", flush=True)
        print("  ->", snapshot_download(repo_id=HF_REPOS[m]))
    print("Downloading SAE ...", flush=True)
    print("  ->", hf_hub_download(repo_id=SAE_REPO, filename=SAE_FILE, repo_type="model"))


if __name__ == "__main__":
    main()
