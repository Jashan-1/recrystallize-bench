"""Hidden-state extraction and representation-geometry metrics (CLAUDE.md §2)."""

import numpy as np
import torch

EPS = 1e-8


def get_num_hidden_layers(model) -> int:
    cfg = model.config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "num_hidden_layers"):
        return int(cfg.text_config.num_hidden_layers)
    return int(cfg.num_hidden_layers)


def probe_layers(n_layers: int) -> tuple[int, ...]:
    mid = n_layers // 2
    return tuple(range(mid - 1, mid + 3)) + tuple(range(n_layers - 3, n_layers + 1))


def layer_type_groups(model, layers) -> dict[str, list[int]]:
    """Group hidden-state indices by decoder layer type, e.g. Qwen3.5 linear_attention vs full_attention.

    hidden_states[l] is the output of decoder layer l - 1 (hidden_states[0] is the embedding).
    """
    cfg = getattr(model.config, "text_config", model.config)
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * get_num_hidden_layers(model)
    groups: dict[str, list[int]] = {}
    for l in layers:
        groups.setdefault(types[l - 1] if l > 0 else "embedding", []).append(l)
    return groups


def render_chat(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    # Llama-3.2's template inserts today's date unless date_string is set; pin it to the template default.
    kw = dict(tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, **kw)


def encode_prompts(tok, prompts, max_length: int = 512):
    """Left-pad and left-truncate so position -1 is always the final chat-template token."""
    orig_pad, orig_trunc = tok.padding_side, tok.truncation_side
    tok.padding_side, tok.truncation_side = "left", "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        return tok([render_chat(tok, p) for p in prompts], return_tensors="pt", padding=True,
                   truncation=True, max_length=max_length, add_special_tokens=False)
    finally:
        tok.padding_side, tok.truncation_side = orig_pad, orig_trunc


@torch.no_grad()
def extract_last_token_states(model, tok, prompts, layers=None, batch_size: int = 16) -> dict[int, np.ndarray]:
    n_layers = get_num_hidden_layers(model)
    layers = probe_layers(n_layers) if layers is None else layers
    was_training = model.training
    model.eval()
    out = {l: [] for l in layers}
    try:
        for i in range(0, len(prompts), batch_size):
            enc = encode_prompts(tok, prompts[i:i + batch_size]).to(model.device)
            # logits_to_keep=1: full-vocab logits for every token are never used here and cost GBs.
            hs = model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
            assert len(hs) == n_layers + 1, f"Expected {n_layers + 1} hidden states, got {len(hs)}"
            for l in layers:
                out[l].append(hs[l][:, -1, :].float().cpu().numpy())
    finally:
        model.train(was_training)
    return {l: np.concatenate(v, axis=0) for l, v in out.items()}


def _center(H: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.float64)
    return H - H.mean(axis=0, keepdims=True)


def top_k_basis(H: np.ndarray, k: int = 16) -> np.ndarray:
    """Top-k orthonormal PCA basis (d x k) of the mean-centered rows of H."""
    n, d = H.shape
    # Centering removes one degree of freedom, so N prompts span at most N - 1 directions.
    if k > min(n - 1, d):
        raise ValueError(f"k={k} needs at least {k + 1} prompts and d >= k; got N={n}, d={d}")
    _, _, Vt = np.linalg.svd(_center(H), full_matrices=False)
    return Vt[:k].T


def mean_principal_angle(Q0: np.ndarray, QN: np.ndarray) -> float:
    """Mean principal angle in degrees between the subspaces spanned by orthonormal Q0 and QN."""
    s = np.clip(np.linalg.svd(Q0.T @ QN, compute_uv=False), 0.0, 1.0)
    return float(np.degrees(np.arccos(s)).mean())


def orthogonal_energy(HN: np.ndarray, Q0: np.ndarray) -> float:
    """Fraction of centered variance of HN outside span(Q0)."""
    Hc = _center(HN)
    return float(1.0 - np.linalg.norm(Hc @ Q0) ** 2 / (np.linalg.norm(Hc) ** 2 + 1e-12))


def effective_rank(H: np.ndarray) -> float:
    s = np.linalg.svd(_center(H), compute_uv=False)
    p = s / (s.sum() + 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def lid_mle(H: np.ndarray, k: int = 10) -> float:
    """Levina–Bickel MLE intrinsic dimension, averaged over points."""
    H = np.asarray(H, dtype=np.float64)
    if k >= H.shape[0]:
        raise ValueError(f"k={k} needs at least {k + 1} points; got N={H.shape[0]}")
    sq = (H * H).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * H @ H.T, 0.0))
    np.fill_diagonal(D, np.inf)
    T = np.maximum(np.sort(D, axis=1)[:, :k], EPS)
    ratios = np.maximum(T[:, -1:] / T[:, :-1], 1.0 + EPS)
    return float(np.mean(1.0 / np.log(ratios).mean(axis=1)))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al., 2019) between row-aligned representations X and Y."""
    Xc, Yc = _center(X), _center(Y)
    Kx, Ky = Xc @ Xc.T, Yc @ Yc.T  # N x N Gram form: cheaper than d x d when d >> N
    return float((Kx * Ky).sum() / (np.linalg.norm(Kx) * np.linalg.norm(Ky) + 1e-12))
