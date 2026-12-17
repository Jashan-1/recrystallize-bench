import numpy as np
import pytest

from src.geometry import (encode_prompts, effective_rank, length_batched, linear_cka, lid_mle,
                          mean_principal_angle, orthogonal_energy, probe_layers, render_chat, top_k_basis)


def test_probe_layers_depth_relative():
    assert probe_layers(24) == (11, 12, 13, 14, 21, 22, 23, 24)
    assert probe_layers(16) == (7, 8, 9, 10, 13, 14, 15, 16)


def test_synthetic_50_degree_rotation():
    rng = np.random.default_rng(0)
    d, k, n, theta = 896, 16, 200, np.radians(50.0)
    I = np.eye(d)
    Q0 = I[:, :k]
    QN = np.cos(theta) * I[:, :k] + np.sin(theta) * I[:, k:2 * k]  # every principal angle is exactly 50°
    Z = rng.standard_normal((n, k)) * np.linspace(10, 1, k)  # distinct variances -> well-defined PCA
    H0, HN = Z @ Q0.T, Z @ QN.T

    assert mean_principal_angle(top_k_basis(H0, k), top_k_basis(HN, k)) == pytest.approx(50.0, abs=0.1)
    assert orthogonal_energy(HN, top_k_basis(H0, k)) == pytest.approx(np.sin(theta) ** 2, abs=1e-6)
    assert mean_principal_angle(top_k_basis(H0, k), top_k_basis(H0, k)) == pytest.approx(0.0, abs=0.1)
    assert linear_cka(H0, H0) == pytest.approx(1.0)
    assert effective_rank(H0) <= k + 1e-6


def test_top_k_basis_rejects_too_few_prompts():
    with pytest.raises(ValueError):
        top_k_basis(np.random.default_rng(0).standard_normal((8, 896)), k=16)


def test_lid_finite_with_duplicate_rows():
    rng = np.random.default_rng(0)
    H = rng.standard_normal((100, 64))
    H[:50] = H[0]  # half the states identical, as in a collapsed model
    assert np.isfinite(lid_mle(H, k=10))
    assert np.isfinite(lid_mle(np.ones((50, 64)), k=10))
    assert 5 < lid_mle(rng.standard_normal((500, 8)), k=10) < 11  # sanity: ~8-dim Gaussian


def test_left_truncation_keeps_final_template_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except OSError as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    orig = (tok.padding_side, tok.truncation_side)
    long_prompt = " ".join(["word"] * 600)
    full_ids = tok(render_chat(tok, long_prompt), add_special_tokens=False).input_ids
    assert len(full_ids) > 512

    enc = encode_prompts(tok, [long_prompt, "hi"], max_length=512)
    assert enc.input_ids.shape[1] == 512
    assert enc.input_ids[0].tolist() == full_ids[-512:]  # tail (assistant header) preserved
    assert enc.attention_mask[:, -1].tolist() == [1, 1]  # left padding: last position is real for every row
    assert (tok.padding_side, tok.truncation_side) == orig


def test_length_batched_keeps_order_and_halves_on_oom():
    import torch
    items = ["a" * n for n in [3, 9, 1, 7, 5, 2, 8]]
    sizes = []

    def fn(batch):
        sizes.append(len(batch))
        if len(batch) > 2:
            raise torch.OutOfMemoryError("fake")
        assert [len(x) for x in batch] == sorted((len(x) for x in batch), reverse=True)
        return [len(x) for x in batch]

    assert length_batched(fn, items, 8) == [3, 9, 1, 7, 5, 2, 8]
    assert sizes[:3] == [7, 4, 2]
    sizes.clear()
    length_batched(fn, items, 8)  # the halved size is remembered: no repeat OOM
    assert max(sizes) == 2
