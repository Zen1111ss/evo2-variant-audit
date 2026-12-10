"""Thin wrapper around the official `evo2` package.

Kept small on purpose: scoring goes through Evo 2's own `score_sequences`, and
layer activations through its own `forward(return_embeddings=True)`, so any
difference from Arc's numbers can't come from our code.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def _use_bundled_triton_tools() -> None:
    """Point Triton at the CUDA 12 tools it ships with.

    Some images set TRITON_PTXAS_PATH to a system CUDA 13 toolkit, which
    Triton 3.3 (used by Evo 2) rejects with 'only support CUDA 10.0 or higher'.
    """
    import os

    try:
        import triton
    except ImportError:
        return
    bin_dir = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
    for tool in ("ptxas", "cuobjdump", "nvdisasm"):
        path = os.path.join(bin_dir, tool)
        if os.path.isfile(path):
            os.environ[f"TRITON_{tool.upper()}_PATH"] = path


class Evo2Runner:
    def __init__(self, model_name: str = "evo2_7b"):
        _use_bundled_triton_tools()
        from evo2 import Evo2  # imported here so CPU-only tests never need it

        self.model_name = model_name
        self.evo = Evo2(model_name)
        self.tokenizer = self.evo.tokenizer

    @property
    def device(self) -> torch.device:
        return next(self.evo.model.parameters()).device

    def score(self, seqs: Sequence[str], batch_size: int = 1) -> np.ndarray:
        """Mean log-likelihood per letter for each sequence (Arc's default)."""
        return np.asarray(self.evo.score_sequences(list(seqs), batch_size=batch_size), dtype=float)

    @torch.no_grad()
    def layer_activations(self, seq: str, layer_name: str = "blocks.26") -> torch.Tensor:
        """Output of one block for one sequence, shape (length, 4096).

        'blocks.26' is the same module the Arc SAE notebook hooks (it writes it
        as 'blocks-26'); the hook takes output[0] when the block returns a tuple.
        """
        toks = torch.tensor(self.tokenizer.tokenize(seq), dtype=torch.long).unsqueeze(0).to(self.device)
        _, emb = self.evo(toks, return_embeddings=True, layer_names=[layer_name])
        return emb[layer_name][0]
