"""The public Goodfire/Arc sparse autoencoder (SAE) for Evo 2, layer 26.

Ported from Arc's notebook (notebooks/sparse_autoencoder/sparse_autoencoder.ipynb)
so the maths is identical:

    f     = BatchTopK( ReLU(x @ W + b_enc) )     # encode: 4096 -> 32768 features
    x_hat = f @ W.T + b_dec                      # decode: tied weights (same W)

"BatchTopK" here keeps the k * (number of DNA letters) largest values across the
whole input, not exactly k per letter. With k = 64, letters get 64 active
features on average, some more, some fewer.

Checkpoint: huggingface.co/Goodfire/Evo-2-Layer-26-Mixed,
file sae-layer26-mixed-expansion_8-k_64.pt (d_in 4096, expansion 8, k 64).
"""

from __future__ import annotations

from math import prod

import torch

SAE_REPO = "Goodfire/Evo-2-Layer-26-Mixed"
SAE_FILE = "sae-layer26-mixed-expansion_8-k_64.pt"
D_MODEL = 4096
EXPANSION = 8
K = 64

# Evo 2 puts huge activations on the first letters of every sequence (norm ~1000
# at position 0, 5-10x normal at positions 1-8; see results/summaries/diag_sae2_*).
# The SAE cannot reconstruct them and, with BatchTopK, they steal feature slots.
# We always drop the first SKIP_FIRST positions before encoding.
SKIP_FIRST = 16

# Features named in the Evo 2 paper / Arc notebook. Used only as sanity checks.
KNOWN_FEATURES = {
    15680: "coding sequence (CDS)",
    28339: "intron",
    1050: "exon start",
    25666: "exon end",
}


class BatchTopKTiedSAE(torch.nn.Module):
    def __init__(self, d_in: int, d_hidden: int, k: int, device="cpu", dtype=torch.float32):
        super().__init__()
        self.d_in, self.d_hidden, self.k = d_in, d_hidden, k
        w = torch.randn(d_in, d_hidden)
        w = 0.1 * w / torch.linalg.norm(w, dim=0, ord=2, keepdim=True)
        self.W = torch.nn.Parameter(w)
        self.b_enc = torch.nn.Parameter(torch.zeros(d_hidden))
        self.b_dec = torch.nn.Parameter(torch.zeros(d_in))
        self.to(device, dtype)

    def encoder_pre(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W + self.b_enc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.relu(self.encoder_pre(x))
        return self._batch_topk(f, self.k)

    @staticmethod
    def _batch_topk(f: torch.Tensor, k: int) -> torch.Tensor:
        *lead, _ = f.shape
        n_keep = min(k * prod(lead), f.numel())
        flat = f.flatten()
        top = torch.topk(flat, n_keep)
        return torch.zeros_like(flat).scatter(-1, top.indices, top.values).reshape(f.shape)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W.T + self.b_dec

    def forward(self, x: torch.Tensor):
        f = self.encode(x)
        return self.decode(f), f


def load_sae(path: str | None = None, device="cuda", dtype=torch.bfloat16) -> BatchTopKTiedSAE:
    """Load the Goodfire layer-26 SAE. Downloads it (537 MB) if `path` is None."""
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=SAE_REPO, filename=SAE_FILE, repo_type="model")
    state = torch.load(path, weights_only=True, map_location="cpu")
    state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    sae = BatchTopKTiedSAE(D_MODEL, D_MODEL * EXPANSION, K, device="cpu", dtype=torch.float32)
    sae.load_state_dict(state)
    return sae.to(device, dtype)


def fraction_variance_explained(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """1 - (reconstruction error / total variance). Near 1 = SAE rebuilds x well.

    Main use: proving we hooked the right layer of the right model. A wrong
    layer or wrong checkpoint gives a much lower value.
    """
    x, x_hat = x.float(), x_hat.float()
    err = (x - x_hat).pow(2).sum()
    total = (x - x.mean(dim=0, keepdim=True)).pow(2).sum()
    return float(1.0 - err / total)


def encode_sequence(sae: "BatchTopKTiedSAE", acts: torch.Tensor, skip_first: int = SKIP_FIRST) -> torch.Tensor:
    """SAE features for one sequence's activations (length, d), first positions dropped.

    Row i of the result is the letter at position i + skip_first.
    """
    x = acts[skip_first:].to(sae.W.device, sae.W.dtype)
    return sae.encode(x)
