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

# Use conda if present; otherwise a plain venv (e.g. JupyterHub images).
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    conda create -y -n "${ENV_NAME}" python=3.12
  fi
  conda activate "${ENV_NAME}"
else
  PY="${PYTHON:-python3}"
  "$PY" -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)], f"Evo 2 needs Python 3.11 or 3.12, found {sys.version}"'
  VENV="${VENV_DIR:-$HOME/venvs/${ENV_NAME}}"
  [ -d "$VENV" ] || "$PY" -m venv "$VENV"
  source "$VENV/bin/activate"
  echo "Using venv $VENV  (activate later with: source $VENV/bin/activate)"
fi
pip install -U pip wheel setuptools

# 1) PyTorch built for CUDA 12.8 (versions from the Evo 2 README).
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# 2) Flash Attention. Install the prebuilt wheel straight from its GitHub
#    release: no CUDA toolkit (CUDA_HOME / nvcc) needed, no compiling.
#    Falls back to pip's own route if the direct wheel can't be used.
pip install psutil ninja packaging einops
FA_VER=2.8.0.post2
PYTAG=$(python -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')
TORCH_MM=$(python -c 'import torch; print(".".join(torch.__version__.split("+")[0].split(".")[:2]))')
ABI=$(python -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')
OTHER=$([ "$ABI" = TRUE ] && echo FALSE || echo TRUE)
fa_ok() { python -c 'import flash_attn, flash_attn_2_cuda' 2>/dev/null; }
if ! fa_ok; then
  for abi in "$ABI" "$OTHER"; do
    url="https://github.com/Dao-AILab/flash-attention/releases/download/v${FA_VER}/flash_attn-${FA_VER}+cu12torch${TORCH_MM}cxx11abi${abi}-${PYTAG}-${PYTAG}-linux_x86_64.whl"
    echo "Trying prebuilt flash-attn: $url"
    pip install --no-deps --force-reinstall "$url" && fa_ok && break
  done
fi
if ! fa_ok; then
  echo "Prebuilt wheel did not work; trying pip build (needs CUDA_HOME/nvcc)."
  pip install "flash-attn==${FA_VER}" --no-build-isolation
fi
fa_ok && echo "flash-attn OK" || { echo "flash-attn FAILED"; exit 1; }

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
echo "Done. Next: bash scripts/download_brca1.sh"
