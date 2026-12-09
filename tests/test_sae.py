import pytest

torch = pytest.importorskip("torch")

from evo2_audit.sae import BatchTopKTiedSAE, fraction_variance_explained, load_sae  # noqa: E402


def test_batch_topk_keeps_k_per_letter_on_average():
    sae = BatchTopKTiedSAE(d_in=16, d_hidden=64, k=4)
    f = sae.encode(torch.randn(10, 16))
    assert f.shape == (10, 64)
    assert (f > 0).sum().item() <= 4 * 10
    assert (f >= 0).all()


def test_tied_decoder_uses_same_matrix():
    sae = BatchTopKTiedSAE(d_in=8, d_hidden=32, k=32)
    f = torch.relu(torch.randn(3, 32))
    assert torch.allclose(sae.decode(f), f @ sae.W.T + sae.b_dec)


def test_fve_identity_is_one():
    x = torch.randn(50, 8)
    assert fraction_variance_explained(x, x) == pytest.approx(1.0)
    assert fraction_variance_explained(x, torch.zeros_like(x) + x.mean(0)) == pytest.approx(0.0, abs=1e-6)


def test_load_strips_compile_prefix(tmp_path, monkeypatch):
    import evo2_audit.sae as m

    monkeypatch.setattr(m, "D_MODEL", 8)
    monkeypatch.setattr(m, "EXPANSION", 2)
    src = BatchTopKTiedSAE(8, 16, m.K)
    state = {"_orig_mod." + k: v for k, v in src.state_dict().items()}
    torch.save(state, tmp_path / "sae.pt")
    sae = load_sae(str(tmp_path / "sae.pt"), device="cpu", dtype=torch.float32)
    assert torch.equal(sae.W, src.W)
