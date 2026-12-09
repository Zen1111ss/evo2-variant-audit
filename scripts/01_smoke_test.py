"""Step 1: can we load Evo 2 on this GPU and get sensible numbers?

Checks: model loads, scoring returns finite numbers, a real gene fragment scores
higher (less negative) than a shuffled copy of itself, and the layer-26
activations have the shape the SAE expects (length x 4096).

    python scripts/01_smoke_test.py --model evo2_7b
"""

import argparse
import random
import time

import numpy as np

from evo2_audit.model import Evo2Runner
from evo2_audit.runinfo import run_info, write_json

# Start of the notebook's 1 kb human chr17 example (real genomic DNA).
REAL = (
    "TCTGAAAGGACAGTTTTATTGTAGGTACACATGGCTGCCATTTCAAATGTAACTCACAGCTTGTCCATCAGTCC"
    "TTGGAGGTCTTTCTATGAAAGGAGCTTGGTGGCGTCCAAACACCACCCAATGTCCACTTAGAAGTAAGCACCGTGT"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="evo2_7b")
    ap.add_argument("--out", default="results/summaries")
    args = ap.parse_args()

    info = run_info()
    print("Run info:", info)
    if "gpu" not in info:
        raise SystemExit("No CUDA GPU visible. Run this on a GPU node (srun/sbatch).")

    t0 = time.time()
    runner = Evo2Runner(args.model)
    load_s = time.time() - t0
    print(f"Loaded {args.model} in {load_s:.0f} s")

    shuffled = list(REAL)
    random.Random(0).shuffle(shuffled)
    shuffled = "".join(shuffled)

    real_ll, shuf_ll = runner.score([REAL, shuffled])
    print(f"Mean log-likelihood  real: {real_ll:.4f}   shuffled: {shuf_ll:.4f}")

    acts = runner.layer_activations(REAL, "blocks.26")
    print("Layer 26 activations:", tuple(acts.shape), acts.dtype)

    import torch

    checks = {
        "scores_finite": bool(np.isfinite([real_ll, shuf_ll]).all()),
        "real_beats_shuffled": bool(real_ll > shuf_ll),
        "layer26_shape_ok": tuple(acts.shape) == (len(REAL), 4096),
        "layer26_finite": bool(torch.isfinite(acts.float()).all()),
    }
    result = {
        "step": "01_smoke_test", "model": args.model, "load_seconds": round(load_s, 1),
        "real_ll": float(real_ll), "shuffled_ll": float(shuf_ll), "checks": checks,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "run_info": info,
    }
    path = write_json(result, f"{args.out}/01_smoke_{args.model}.json")
    print("Checks:", checks, "\nSaved", path)
    if not all(checks.values()):
        raise SystemExit("A check failed: see above before going further.")


if __name__ == "__main__":
    main()
