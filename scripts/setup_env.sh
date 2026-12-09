#!/usr/bin/env bash
# One-time environment setup on the GPU cluster (Linux, NVIDIA GPU).
#
# Uses Evo 2's "light install": the 7B models run in bfloat16 and do NOT need
# NVIDIA Transformer Engine / FP8. Flash Attention 2 needs an Ampere-or-newer GPU
# (A100, A40, L40, RTX 30xx/40xx, H100...). V100 and older will not work.
#
# Usage (from the repo root, ideally on a GPU node or a node with CUDA loaded):
#   bash scripts/setup_env.sh
#
# If your cluster uses modules, load CUDA first, e.g.:  module load devel/cuda/12.4
# (the exact module name differs per cluster: `module avail cuda`).
set -euo pipefail

ENV_NAME="${ENV_NAME:-evo2}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Load it first (e.g. 'module load devel/miniforge') or install Miniforge." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
  conda create -y -n "${ENV_NAME}" python=3.12
fi
conda activate "${ENV_NAME}"

# 1) PyTorch built for CUDA 12.8 (versions from the Evo 2 README).
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# 2) Flash Attention. Usually a prebuilt wheel is found; if it starts compiling
#    from source it can take 30+ min and needs CUDA nvcc on the PATH.
pip install flash-attn==2.8.0.post2 --no-build-isolation

# 3) Evo 2 itself, then this project with its extras.
pip install evo2
pip install -e ".[gpu,dev]"

python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
EOF

echo
echo "Done. Next: conda activate ${ENV_NAME} && bash scripts/download_brca1.sh"
