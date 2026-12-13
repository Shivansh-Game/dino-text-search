"""High-level API for fitting custom domain adapters on a user's own dataset.

Supports two input formats:
  1. Precomputed DINO embeddings (`V` of shape `(N, d_img)`) + `captions`
     (fastest for users who already have a DINO vector DB—no image re-encoding).
  2. Raw `images` (PIL Images or file paths) + `captions` + `vision_model`.

`captions` can be either:
  - `list[str]` of length `N` (one caption per image), or
  - `list[list[str]]` of length `N` (multiple captions per image; recommended for InfoNCE).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from .procrustes import ProcrustesRotation, RotationMode, fit_rotation, l2_normalize

AdapterMethod = Literal["infonce_mlp", "infonce_linear", "ridge", "orthogonal"]


def _normalize_captions(captions: Sequence[str | Sequence[str]], n_expected: int) -> list[list[str]]:
    """Validate and normalize `captions` into `list[list[str]]` of length `n_expected`."""
    if not isinstance(captions, Sequence) or isinstance(captions, (str, bytes)):
        raise TypeError(
            "`captions` must be a list of strings (length N) or a list of caption lists "
            "(length N, e.g. [['a red shoe', 'sneaker on white'], ...])."
        )
    if len(captions) != n_expected:
        raise ValueError(
            f"Length mismatch: got {n_expected} images/embeddings but {len(captions)} caption entries. "
            "Provide exactly one string or one list of strings per image."
        )
    out: list[list[str]] = []
    for idx, item in enumerate(captions):
        if isinstance(item, str):
            cleaned = [item.strip()] if item.strip() else []
        elif isinstance(item, Sequence) and not isinstance(item, bytes):
            cleaned = [str(c).strip() for c in item if str(c).strip()]
        else:
            raise TypeError(
                f"Invalid caption entry at index {idx}: expected str or list[str], got {type(item).__name__}."
            )
        if not cleaned:
            raise ValueError(f"Empty caption list at index {idx}; every image needs at least one non-empty caption.")
        out.append(cleaned)
    return out


def fit_ridge(
    V: np.ndarray,
    T: np.ndarray,
    mode: RotationMode = "raw_cosine",
    metadata: dict[str, Any] | None = None,
) -> ProcrustesRotation:
    """Fit a closed-form T -> V Ridge linear map with auto-tuned scale-invariant lambda (pure NumPy)."""
    V64 = np.asarray(V, dtype=np.float64)
    T64 = np.asarray(T, dtype=np.float64)
    if V64.ndim != 2 or T64.ndim != 2:
        raise ValueError(f"Expected 2D arrays V and T, got {V64.shape} and {T64.shape}.")
    if V64.shape[0] != T64.shape[0]:
        raise ValueError(f"Mismatched row counts: V has {V64.shape[0]}, T has {T64.shape[0]}.")
    n = V64.shape[0]
    if n < 10:
        raise ValueError(f"Need at least 10 paired samples for fit_ridge, got {n}.")

    n_val = max(2, min(2000, max(1, n // 10)))
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    V_tr, T_tr = V64[tr_idx], T64[tr_idx]
    V_va, T_va = V64[val_idx], T64[val_idx]

    mu_t = T_tr.mean(axis=0)
    Tn_tr = l2_normalize(T_tr - mu_t).astype(np.float64)
    Tn_va = l2_normalize(T_va - mu_t).astype(np.float64)

    if mode == "centered":
        mu_v = V_tr.mean(axis=0)
        Vn_tr = l2_normalize(V_tr - mu_v).astype(np.float64)
        Vn_va = l2_normalize(V_va - mu_v).astype(np.float64)
    elif mode == "raw_cosine":
        mu_v = np.zeros(V64.shape[1], dtype=np.float64)
        Vn_tr = l2_normalize(V_tr).astype(np.float64)
        Vn_va = l2_normalize(V_va).astype(np.float64)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    G = Tn_tr.T @ Tn_tr
    C = Tn_tr.T @ Vn_tr
    d_txt = G.shape[0]
    eye = np.eye(d_txt, dtype=np.float64)
    eig_scale = max(float(np.trace(G)) / d_txt, 1e-8)

    best_alpha, best_r1 = 0.1, -1.0
    for alpha in (1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0):
        lam = alpha * eig_scale
        M = np.linalg.solve(G + lam * eye, C)
        Q_va = l2_normalize(Tn_va @ M)
        sim = Q_va @ Vn_va.T
        r1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(n_val)))
        if r1 > best_r1:
            best_r1, best_alpha = r1, alpha

    mu_t_full = T64.mean(axis=0)
    Tn_full = l2_normalize(T64 - mu_t_full).astype(np.float64)
    if mode == "centered":
        mu_v_full = V64.mean(axis=0)
        Vn_full = l2_normalize(V64 - mu_v_full).astype(np.float64)
    else:
        mu_v_full = np.zeros(V64.shape[1], dtype=np.float64)
        Vn_full = l2_normalize(V64).astype(np.float64)

    G_full = Tn_full.T @ Tn_full
    lam_full = best_alpha * max(float(np.trace(G_full)) / d_txt, 1e-8)
    M_full = np.linalg.solve(G_full + lam_full * eye, Tn_full.T @ Vn_full)

    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    meta["map_type"] = "ridge"
    meta["ridge_alpha"] = str(best_alpha)
    meta["ridge_lambda"] = f"{lam_full:.4f}"
    meta["num_pairs"] = str(n)

    return ProcrustesRotation(
        R=M_full.T.astype(np.float32),
        mu_v=mu_v_full.astype(np.float32),
        mu_t=mu_t_full.astype(np.float32),
        mode=mode,
        metadata=meta,
    )


def _fit_infonce(
    V: np.ndarray,
    T_all: np.ndarray,
    offsets: np.ndarray,
    T_mean: np.ndarray,
    mode: RotationMode = "raw_cosine",
    use_mlp: bool = True,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1e-3,
    device: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ProcrustesRotation:
    """Train a linear or residual 2-layer GELU MLP adapter with symmetric InfoNCE."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "Training an InfoNCE adapter requires PyTorch. Install with: pip install 'dino-text-search[hf]' "
            "(or use method='ridge' / 'orthogonal' for pure-NumPy fitting)."
        ) from exc

    from .encoders import _resolve_device

    torch.manual_seed(42)
    n, d_img = V.shape
    d_txt = T_mean.shape[1]
    if n < 32:
        raise ValueError(
            f"InfoNCE training needs at least 32 paired examples (got {n}). "
            "For very small datasets, use method='ridge' or method='orthogonal'."
        )

    mu_t = T_mean.mean(axis=0).astype(np.float32)
    if mode == "centered":
        mu_v = V.mean(axis=0).astype(np.float32)
        Vn_all = l2_normalize(V.astype(np.float32) - mu_v)
    else:
        mu_v = np.zeros(d_img, dtype=np.float32)
        Vn_all = l2_normalize(V.astype(np.float32))

    Tn_flat = l2_normalize(T_all.astype(np.float32) - mu_t)
    Tn_mean = l2_normalize(T_mean.astype(np.float32) - mu_t)

    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = max(8, min(1500, n // 10))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Warm-start R from closed-form ridge on train split
    G_init = Tn_mean[tr_idx].astype(np.float64).T @ Tn_mean[tr_idx].astype(np.float64)
    lam_init = 0.25 * max(float(np.trace(G_init)) / d_txt, 1e-8)
    M_init = np.linalg.solve(
        G_init + lam_init * np.eye(d_txt, dtype=np.float64),
        Tn_mean[tr_idx].astype(np.float64).T @ Vn_all[tr_idx].astype(np.float64),
    ).astype(np.float32)

    dev = torch.device(_resolve_device(device))
    V_tr = torch.from_numpy(Vn_all[tr_idx]).to(dev)
    V_va = torch.from_numpy(Vn_all[val_idx]).to(dev)
    T_va = torch.from_numpy(Tn_flat[offsets[val_idx]]).to(dev)

    starts = torch.from_numpy(offsets[tr_idx].astype(np.int64)).to(dev)
    counts = torch.from_numpy((offsets[tr_idx + 1] - offsets[tr_idx]).astype(np.int64)).to(dev)
    T_flat_dev = torch.from_numpy(Tn_flat).to(dev)

    class _Adapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.R = nn.Parameter(torch.from_numpy(M_init.T.copy()))
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
            self.use_mlp = use_mlp
            if use_mlp:
                d_hid = min(2048, max(1024, d_img))
                self.fc1 = nn.Linear(d_txt, d_hid)
                self.fc2 = nn.Linear(d_hid, d_img)
                self.drop = nn.Dropout(0.1)
                nn.init.zeros_(self.fc2.weight)
                nn.init.zeros_(self.fc2.bias)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            out = t @ self.R.T
            if self.use_mlp:
                h = F.gelu(self.fc1(t), approximate="tanh")
                out = out + self.fc2(self.drop(h))
            return F.normalize(out, dim=-1)

    net = _Adapter().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    eff_bs = min(batch_size, len(tr_idx))
    best_r1 = -1.0
    best_state = None

    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(tr_idx), device=dev)
        rand_off = (torch.rand(len(tr_idx), device=dev) * counts.float()).long()
        cap_idx = starts + rand_off

        for i in range(0, len(tr_idx), eff_bs):
            b = order[i : i + eff_bs]
            if b.numel() < 4:
                continue
            q_b = net(T_flat_dev[cap_idx[b]])
            v_b = V_tr[b]
            scale = net.log_scale.exp().clamp(max=100.0)
            logits = scale * (q_b @ v_b.T)
            labels = torch.arange(b.numel(), device=dev)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            sim = net(T_va) @ V_va.T
            r1 = float((sim.argmax(dim=1) == torch.arange(n_val, device=dev)).float().mean().item())
            if r1 > best_r1:
                best_r1 = r1
                best_state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}

    assert best_state is not None
    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    meta["map_type"] = "infonce_mlp" if use_mlp else "infonce_linear"
    meta["val_r1"] = f"{best_r1:.4f}"
    meta["epochs"] = str(epochs)
    meta["num_pairs"] = str(n)

    if use_mlp:
        return ProcrustesRotation(
            R=best_state["R"].astype(np.float32),
            mu_v=mu_v,
            mu_t=mu_t,
            mode=mode,
            metadata=meta,
            W1=best_state["fc1.weight"].astype(np.float32),
            b1=best_state["fc1.bias"].astype(np.float32),
            W2=best_state["fc2.weight"].astype(np.float32),
            b2=best_state["fc2.bias"].astype(np.float32),
        )
    return ProcrustesRotation(
        R=best_state["R"].astype(np.float32),
        mu_v=mu_v,
        mu_t=mu_t,
        mode=mode,
        metadata=meta,
    )


def fit_adapter(
    captions: Sequence[str | Sequence[str]],
    *,
    image_embeddings: np.ndarray | None = None,
    images: Sequence[Any] | None = None,
    vision_model: str = "dinov2-vitb14",
    pooling: Literal["cls", "cls+mean_patch"] = "cls",
    text_model: str = "all-mpnet-base-v2",
    method: AdapterMethod = "infonce_mlp",
    mode: RotationMode = "raw_cosine",
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1e-3,
    encode_batch_size: int = 64,
    device: str | None = None,
    save_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> ProcrustesRotation:
    """Fit a custom text -> DINO alignment adapter on your own dataset.

    Provide **either** precomputed ``image_embeddings`` (shape ``(N, d_img)`` from your
    existing DINO vector DB) **or** raw ``images`` (list of PIL Images or image paths),
    paired with ``captions`` (a ``list[str]`` of length ``N``, or ``list[list[str]]`` of
    multiple captions per image).

    Example (from an existing DINO vector DB)::

        from dino_text import fit_adapter, DinoTextQuery

        adapter = fit_adapter(
            captions=["red running shoe", "blue denim jacket", ...],
            image_embeddings=my_dino_vectors,   # shape (N, 768)
            method="infonce_mlp",
            mode="raw_cosine",
            save_path="my_catalog_adapter.safetensors",
        )
        query = DinoTextQuery.from_file("my_catalog_adapter.safetensors")
        q_vec = query.encode("white leather sneakers")
    """
    if (image_embeddings is None) == (images is None):
        raise ValueError(
            "Provide exactly one of `image_embeddings` (np.ndarray of shape (N, d_img)) "
            "or `images` (list of PIL Images or image file paths)."
        )

    if image_embeddings is not None:
        V = np.asarray(image_embeddings, dtype=np.float32)
        if V.ndim != 2:
            raise ValueError(
                f"`image_embeddings` must be a 2D array of shape (N, d_img), got shape {V.shape}."
            )
        n = int(V.shape[0])
    else:
        assert images is not None
        n = len(images)

    cap_lists = _normalize_captions(captions, n)

    if image_embeddings is None:
        from PIL import Image
        from .encoders import DinoVisionEncoder

        pil_imgs = [
            Image.open(img).convert("RGB") if isinstance(img, (str, Path)) else img
            for img in images  # type: ignore[union-attr]
        ]
        vis_enc = DinoVisionEncoder(vision_model, pooling=pooling, device=device)
        V = vis_enc.encode(pil_imgs, batch_size=encode_batch_size)

    from .encoders import PlatonicTextEncoder

    txt_enc = PlatonicTextEncoder(text_model, device=device)
    flat_caps = [c for caps in cap_lists for c in caps]
    counts = [len(caps) for caps in cap_lists]
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)

    T_all = txt_enc.encode(flat_caps, batch_size=max(encode_batch_size, 128))
    T_norm = l2_normalize(T_all)
    T_mean = np.empty((n, T_all.shape[1]), dtype=np.float32)
    for idx in range(n):
        T_mean[idx] = T_norm[offsets[idx] : offsets[idx + 1]].mean(axis=0)

    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    meta.setdefault("text_model", text_model)
    if images is not None:
        meta.setdefault("vision_preset", vision_model)
        meta.setdefault("pooling", pooling)
    meta.setdefault("fit_dataset", "custom")

    if method == "orthogonal":
        rot = fit_rotation(V, T_mean, mode=mode, metadata=meta)
    elif method == "ridge":
        rot = fit_ridge(V, T_mean, mode=mode, metadata=meta)
    elif method == "infonce_linear":
        rot = _fit_infonce(
            V, T_all, offsets, T_mean, mode=mode, use_mlp=False,
            epochs=epochs, batch_size=batch_size, lr=lr, device=device, metadata=meta,
        )
    elif method == "infonce_mlp":
        rot = _fit_infonce(
            V, T_all, offsets, T_mean, mode=mode, use_mlp=True,
            epochs=epochs, batch_size=batch_size, lr=lr, device=device, metadata=meta,
        )
    else:
        raise ValueError(
            f"Unknown method {method!r}. Choose from: 'infonce_mlp', 'infonce_linear', 'ridge', 'orthogonal'."
        )

    if save_path is not None:
        rot.save(save_path)
    return rot