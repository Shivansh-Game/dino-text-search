#!/usr/bin/env python3
"""High-accuracy parallel Modal GPU runner for DINOv2 / DINOv3 text-search alignment packs.

Features:
  1. Multi-dataset training: Flickr30k (29k) + COCO-Caption val (40.5k) = ~69.5k unique
     images (~347k captions), evaluated on the fixed 1,000-image Flickr30k test split.
  2. Caches BOTH text embeddings (all captions + per-image means) AND DINO vision
     embeddings on the Modal Volume so comparing text encoders or tuning adapters is fast.
  3. Benchmarks multiple text encoders side-by-side (`platonic-jepa-wiki-bert-b` AND
     `all-mpnet-base-v2`) against the exact same cached DINO embeddings.
  4. Fits up to 4 alignment families in `.safetensors`:
       - `orthogonal`: closed-form Orthogonal Procrustes (SVD)
       - `ridge`: closed-form T -> V Ridge regression (auto-tuned scale-invariant lambda)
       - `infonce_linear`: linear W trained with symmetric InfoNCE contrastive loss (~15s GPU)
       - `infonce_mlp`: residual 2-layer GELU MLP trained with InfoNCE + random 5-caption
         sampling per epoch (~25s GPU; pure-NumPy inference in `dino_text`)

Quick A/B test on DINOv2-B + DINOv2-L:
    modal run scripts/modal_fit_pack.py --models "dinov2-vitb14,dinov2-vitl14" --text-models "platonic-jepa-wiki-bert-b,all-mpnet-base-v2" --out-dir rotations

Full 7-model run:
    modal run scripts/modal_fit_pack.py --models "dinov2-vits14,dinov2-vitb14,dinov2-vitl14,dinov2-vitg14,dinov3-vitl16,dinov3-vith16plus,dinov3-vit7b16" --text-models "platonic-jepa-wiki-bert-b,all-mpnet-base-v2" --out-dir rotations
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

CACHE_DIR = "/cache"
HF_CACHE_DIR = f"{CACHE_DIR}/hf"
EMB_CACHE_DIR = f"{CACHE_DIR}/embeddings"
VIS_CACHE_DIR = f"{CACHE_DIR}/vision_embeddings"
ROT_CACHE_DIR = f"{CACHE_DIR}/rotations"

vol = modal.Volume.from_name("dino-text-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "torchvision",
        "transformers>=4.45",
        "safetensors>=0.4",
        "huggingface_hub>=0.25",
        "datasets>=3.0",
        "pillow>=10.0",
        "numpy>=1.24",
        "tqdm>=4.66",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_DATASETS_CACHE": f"{HF_CACHE_DIR}/datasets",
        }
    )
    .add_local_python_source("dino_text")
)

app = modal.App("dino-text-rotation-pack", image=image)

hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


def _sanitize(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def _data_key(
    dataset: str,
    split: str,
    max_train: int,
    max_test: int,
    extra_dataset: str,
    extra_split: str,
    extra_max_train: int,
) -> str:
    extra_tag = f"{extra_dataset}_{extra_split}_{extra_max_train}" if extra_dataset else "none"
    return _sanitize(f"v4_{dataset}_{split}_{max_train}_{max_test}__{extra_tag}")


def _text_cache_key(data_key: str, text_model: str) -> str:
    return _sanitize(f"{data_key}__{text_model}")


def _open_dataset_slices(
    dataset: str,
    split: str,
    max_train: int,
    max_test: int,
    caption_col: str,
    extra_dataset: str,
    extra_split: str,
    extra_max_train: int,
    extra_caption_col: str,
):
    """Open Hugging Face Arrow datasets lazily (no eager PIL decoding in RAM)."""
    from datasets import load_dataset

    ds_main = load_dataset(dataset, split=split)
    total_main = min(len(ds_main), max_train + max_test)
    n_test = min(max_test, total_main // 5)
    n_train_main = total_main - n_test

    train_slices = [(ds_main, 0, n_train_main, "image", caption_col)]
    test_slice = (ds_main, n_train_main, total_main, "image", caption_col)

    if extra_dataset and extra_max_train > 0:
        ds_extra = load_dataset(extra_dataset, split=extra_split)
        n_extra = min(len(ds_extra), extra_max_train)
        train_slices.append((ds_extra, 0, n_extra, "image", extra_caption_col))

    return train_slices, test_slice


def _extract_caption_lists(ds, start: int, end: int, caption_col: str) -> list[list[str]]:
    """Read only the caption column (no image decoding) for rows [start, end)."""
    raw_col = ds.select(range(start, end))[caption_col]
    out: list[list[str]] = []
    for cap in raw_col:
        if isinstance(cap, list):
            caps = [str(c).strip() for c in cap if str(c).strip()]
        else:
            caps = [str(cap).strip()]
        out.append(caps if caps else [""])
    return out


def _encode_dino_slices(
    model_name: str,
    slices: list[tuple],
    batch_size: int,
    processor=None,
    model=None,
):
    """Stream PIL images in batches from Arrow slices and extract `cls` & block-norm `cls+mean_patch`."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    from dino_text.encoders import VISION_PRESETS

    model_id = VISION_PRESETS.get(model_name, model_name)
    if processor is None:
        processor = AutoImageProcessor.from_pretrained(model_id)
    if model is None:
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda").eval()
    patch_start = 1 + int(getattr(model.config, "num_register_tokens", 0))

    cls_chunks, both_chunks = [], []
    with torch.no_grad():
        for ds, start, end, image_col, _ in slices:
            for i in range(start, end, batch_size):
                j = min(i + batch_size, end)
                batch_imgs = [img.convert("RGB") for img in ds[i:j][image_col]]
                inputs = processor(images=batch_imgs, return_tensors="pt").to("cuda")
                hidden = model(**inputs).last_hidden_state.float()
                cls_tok = hidden[:, 0]
                mean_patch = hidden[:, patch_start:].mean(dim=1)
                cls_unit = F.normalize(cls_tok, dim=-1)
                patch_unit = F.normalize(mean_patch, dim=-1)
                cls_chunks.append(cls_tok.cpu().numpy().astype(np.float16))
                both_chunks.append(
                    torch.cat([cls_unit, patch_unit], dim=-1).cpu().numpy().astype(np.float16)
                )

    return (
        model_id,
        processor,
        model,
        np.concatenate(cls_chunks, axis=0),
        np.concatenate(both_chunks, axis=0),
    )


def _fit_ridge_map(
    V: "np.ndarray",
    T: "np.ndarray",
    mode: str = "centered",
    metadata: dict | None = None,
):
    """Fit a T -> V ridge-regularized linear map M (auto-tuning scale-invariant lambda)."""
    import numpy as np

    from dino_text.procrustes import ProcrustesRotation, l2_normalize

    V64 = np.asarray(V, dtype=np.float64)
    T64 = np.asarray(T, dtype=np.float64)
    n = V64.shape[0]
    n_val = max(500, min(2000, n // 10))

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
    else:
        mu_v = np.zeros(V64.shape[1], dtype=np.float64)
        Vn_tr = l2_normalize(V_tr).astype(np.float64)
        Vn_va = l2_normalize(V_va).astype(np.float64)

    G = Tn_tr.T @ Tn_tr
    C = Tn_tr.T @ Vn_tr
    d_txt = G.shape[0]
    eye = np.eye(d_txt, dtype=np.float64)
    eig_scale = float(np.trace(G)) / d_txt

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
    lam_full = best_alpha * (float(np.trace(G_full)) / d_txt)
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
        mode=mode,  # type: ignore[arg-type]
        metadata=meta,
    )


def _fit_infonce_adapter(
    V: "np.ndarray",
    T_all: "np.ndarray",
    offsets: "np.ndarray",
    T_mean: "np.ndarray",
    mode: str = "raw_cosine",
    use_mlp: bool = True,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1e-3,
    metadata: dict | None = None,
):
    """Train a linear or residual 2-layer GELU MLP adapter with symmetric InfoNCE on GPU.

    Samples a random caption per image each epoch for free 5x data augmentation, keeping
    the DINO image embeddings 100% frozen. Returns a standard `ProcrustesRotation` that
    runs in pure NumPy at inference time.
    """
    import math
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from dino_text.procrustes import ProcrustesRotation, l2_normalize

    torch.manual_seed(42)
    n, d_img = V.shape
    d_txt = T_mean.shape[1]

    # Compute centering stats on full train set
    mu_t = T_mean.mean(axis=0).astype(np.float32)
    if mode == "centered":
        mu_v = V.mean(axis=0).astype(np.float32)
        Vn_all = l2_normalize(V.astype(np.float32) - mu_v)
    else:
        mu_v = np.zeros(d_img, dtype=np.float32)
        Vn_all = l2_normalize(V.astype(np.float32))

    # Pre-normalize all individual captions and per-image means
    Tn_flat = l2_normalize(T_all.astype(np.float32) - mu_t)
    Tn_mean = l2_normalize(T_mean.astype(np.float32) - mu_t)

    # Shuffled 1,500-image validation split for early-stopping / best-checkpoint selection
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = min(1500, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Warm-start linear skip R from fast closed-form ridge on train split
    G_init = Tn_mean[tr_idx].astype(np.float64).T @ Tn_mean[tr_idx].astype(np.float64)
    lam_init = 0.25 * (float(np.trace(G_init)) / d_txt)
    M_init = np.linalg.solve(
        G_init + lam_init * np.eye(d_txt, dtype=np.float64),
        Tn_mean[tr_idx].astype(np.float64).T @ Vn_all[tr_idx].astype(np.float64),
    ).astype(np.float32)  # (d_txt, d_img)

    device = torch.device("cuda")
    V_tr_gpu = torch.from_numpy(Vn_all[tr_idx]).to(device)
    V_va_gpu = torch.from_numpy(Vn_all[val_idx]).to(device)
    # Use first caption of each val image for realistic single-query validation
    val_first_pos = offsets[val_idx]
    T_va_gpu = torch.from_numpy(Tn_flat[val_first_pos]).to(device)

    starts = offsets[tr_idx]
    counts = offsets[tr_idx + 1] - starts
    T_flat_gpu = torch.from_numpy(Tn_flat).to(device)
    starts_gpu = torch.from_numpy(starts.astype(np.int64)).to(device)
    counts_gpu = torch.from_numpy(counts.astype(np.int64)).to(device)

    class _Adapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.R = nn.Parameter(torch.from_numpy(M_init.T.copy()))  # (d_img, d_txt)
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
            self.use_mlp = use_mlp
            if use_mlp:
                d_hid = min(2048, max(1024, d_img))
                self.fc1 = nn.Linear(d_txt, d_hid)
                self.fc2 = nn.Linear(d_hid, d_img)
                self.drop = nn.Dropout(0.1)
                # Zero-init residual output so training starts cleanly from the ridge solution
                nn.init.zeros_(self.fc2.weight)
                nn.init.zeros_(self.fc2.bias)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            out = t @ self.R.T
            if self.use_mlp:
                h = F.gelu(self.fc1(t), approximate="tanh")
                out = out + self.fc2(self.drop(h))
            return F.normalize(out, dim=-1)

    net = _Adapter().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_r1 = -1.0
    best_state = None
    n_tr = len(tr_idx)

    for _ in range(epochs):
        net.train()
        order = torch.randperm(n_tr, device=device)
        # Pick 1 random caption per training image this epoch
        rand_off = (torch.rand(n_tr, device=device) * counts_gpu.float()).long()
        cap_idx = starts_gpu + rand_off

        for i in range(0, n_tr, batch_size):
            b = order[i : i + batch_size]
            if b.numel() < 16:
                continue
            v_b = V_tr_gpu[b]
            t_b = T_flat_gpu[cap_idx[b]]
            q_b = net(t_b)
            scale = net.log_scale.exp().clamp(max=100.0)
            logits = scale * (q_b @ v_b.T)
            labels = torch.arange(b.numel(), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            q_va = net(T_va_gpu)
            sim = q_va @ V_va_gpu.T
            r1 = float((sim.argmax(dim=1) == torch.arange(n_val, device=device)).float().mean().item())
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
            mode=mode,  # type: ignore[arg-type]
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
        mode=mode,  # type: ignore[arg-type]
        metadata=meta,
    )


def _run_vision_worker(
    model_name: str,
    poolings: list[str],
    map_types: list[str],
    text_models: list[str],
    dataset: str,
    split: str,
    max_train: int,
    max_test: int,
    caption_col: str,
    extra_dataset: str,
    extra_split: str,
    extra_max_train: int,
    extra_caption_col: str,
    batch_size: int,
) -> tuple[list[dict], list[tuple[str, str, bytes]]]:
    import numpy as np

    from dino_text.encoders import VISION_PRESETS
    from dino_text.eval import evaluate_retrieval, mutual_knn
    from dino_text.procrustes import fit_rotation

    vol.reload()
    dkey = _data_key(dataset, split, max_train, max_test, extra_dataset, extra_split, extra_max_train)
    vis_dir = Path(VIS_CACHE_DIR) / dkey / _sanitize(model_name)
    model_id = VISION_PRESETS.get(model_name, model_name)

    if (vis_dir / "V_train_cls.npy").exists() and (vis_dir / "V_test_both.npy").exists():
        print(f"[{model_name}] Reusing cached DINO embeddings from {vis_dir}")
        V_train_cls = np.load(vis_dir / "V_train_cls.npy").astype(np.float32)
        V_train_both = np.load(vis_dir / "V_train_both.npy").astype(np.float32)
        V_test_cls = np.load(vis_dir / "V_test_cls.npy").astype(np.float32)
        V_test_both = np.load(vis_dir / "V_test_both.npy").astype(np.float32)
    else:
        train_slices, test_slice = _open_dataset_slices(
            dataset,
            split,
            max_train,
            max_test,
            caption_col,
            extra_dataset,
            extra_split,
            extra_max_train,
            extra_caption_col,
        )
        n_train = sum(end - start for _, start, end, _, _ in train_slices)
        n_test = test_slice[2] - test_slice[1]
        print(f"[{model_name}] Streaming {n_train} train + {n_test} test images (bs={batch_size})...")
        model_id, processor, model, V_tr_c16, V_tr_b16 = _encode_dino_slices(
            model_name, train_slices, batch_size
        )
        _, _, _, V_te_c16, V_te_b16 = _encode_dino_slices(
            model_name, [test_slice], batch_size, processor=processor, model=model
        )
        vis_dir.mkdir(parents=True, exist_ok=True)
        np.save(vis_dir / "V_train_cls.npy", V_tr_c16)
        np.save(vis_dir / "V_train_both.npy", V_tr_b16)
        np.save(vis_dir / "V_test_cls.npy", V_te_c16)
        np.save(vis_dir / "V_test_both.npy", V_te_b16)
        vol.commit()
        V_train_cls = V_tr_c16.astype(np.float32)
        V_train_both = V_tr_b16.astype(np.float32)
        V_test_cls = V_te_c16.astype(np.float32)
        V_test_both = V_te_b16.astype(np.float32)

    pooling_map = {
        "cls": (V_train_cls, V_test_cls),
        "cls+mean_patch": (V_train_both, V_test_both),
    }

    rot_dir = Path(ROT_CACHE_DIR)
    rot_dir.mkdir(parents=True, exist_ok=True)
    fit_dataset_label = f"{dataset}+{extra_dataset}" if extra_dataset else dataset

    rows: list[dict] = []
    artifacts: list[tuple[str, str, bytes]] = []  # (text_model, fname, raw_bytes)

    for text_model in text_models:
        tkey = _text_cache_key(dkey, text_model)
        emb_dir = Path(EMB_CACHE_DIR) / tkey
        T_train_mean = np.load(emb_dir / "T_train_mean.npy").astype(np.float32)
        T_train_all = np.load(emb_dir / "T_train_all.npy").astype(np.float32)
        offsets = np.load(emb_dir / "T_train_offsets.npy")
        T_test = np.load(emb_dir / "T_test_first.npy").astype(np.float32)

        for pooling in poolings:
            V_train, V_test = pooling_map[pooling]
            preset_key = f"{model_name}-{pooling.replace('+', '_')}"
            mknn = mutual_knn(V_test, T_test, k=10)

            for map_type in map_types:
                for mode in ("raw_cosine", "centered"):
                    meta = {
                        "vision_model": model_id,
                        "vision_preset": model_name,
                        "pooling": pooling,
                        "cls_patch_norm": "l2_per_block" if pooling == "cls+mean_patch" else "none",
                        "text_model": text_model,
                        "fit_dataset": fit_dataset_label,
                        "map_type": map_type,
                    }
                    if map_type == "orthogonal":
                        rot = fit_rotation(V_train, T_train_mean, mode=mode, metadata=meta)
                    elif map_type == "ridge":
                        rot = _fit_ridge_map(V_train, T_train_mean, mode=mode, metadata=meta)
                    elif map_type == "infonce_linear":
                        rot = _fit_infonce_adapter(
                            V_train, T_train_all, offsets, T_train_mean, mode=mode, use_mlp=False, metadata=meta
                        )
                    elif map_type == "infonce_mlp":
                        rot = _fit_infonce_adapter(
                            V_train, T_train_all, offsets, T_train_mean, mode=mode, use_mlp=True, metadata=meta
                        )
                    else:
                        raise ValueError(f"Unknown map_type: {map_type!r}")

                    fname = f"{preset_key}_{map_type}_{mode}.safetensors"
                    out_path = rot.save(rot_dir / _sanitize(text_model) / fname)
                    artifacts.append((text_model, fname, out_path.read_bytes()))

                    m_db = evaluate_retrieval(V_test, T_test, rot, search_space="dino_db")
                    row = {
                        "text_model": text_model,
                        "preset": preset_key,
                        "map": map_type,
                        "mode": mode,
                        "file": fname,
                        "d_img": rot.d_img,
                        "d_txt": rot.d_txt,
                        "train_pairs": int(V_train.shape[0]),
                        "mutual_10nn": round(mknn, 4),
                        "db_t2i_r1": round(m_db["text_to_image"]["R@1"], 4),
                        "db_t2i_r5": round(m_db["text_to_image"]["R@5"], 4),
                        "db_t2i_r10": round(m_db["text_to_image"]["R@10"], 4),
                    }
                    rows.append(row)
                    print(
                        f"[{text_model} | {model_name} | {pooling} | {map_type:14s} | {mode:10s}] "
                        f"dino_db R@1={row['db_t2i_r1']:.3f} R@5={row['db_t2i_r5']:.3f} "
                        f"R@10={row['db_t2i_r10']:.3f} | m10NN={row['mutual_10nn']:.3f}"
                    )

    vol.commit()
    return rows, artifacts


@app.function(gpu="L4", volumes={CACHE_DIR: vol}, secrets=[hf_secret], timeout=2400)
def prepare_text_and_cache(
    dataset: str,
    split: str,
    max_train: int,
    max_test: int,
    caption_col: str,
    extra_dataset: str,
    extra_split: str,
    extra_max_train: int,
    extra_caption_col: str,
    text_model: str,
) -> str:
    import numpy as np

    from dino_text.encoders import PlatonicTextEncoder
    from dino_text.procrustes import l2_normalize

    vol.reload()
    dkey = _data_key(dataset, split, max_train, max_test, extra_dataset, extra_split, extra_max_train)
    tkey = _text_cache_key(dkey, text_model)
    emb_dir = Path(EMB_CACHE_DIR) / tkey
    if (
        (emb_dir / "T_train_mean.npy").exists()
        and (emb_dir / "T_train_all.npy").exists()
        and (emb_dir / "T_test_first.npy").exists()
    ):
        print(f"[{text_model}] Reusing cached text embeddings at {emb_dir}")
        return tkey

    print(f"[{text_model}] Encoding all captions for {dataset} + {extra_dataset or 'none'}...")
    train_slices, test_slice = _open_dataset_slices(
        dataset,
        split,
        max_train,
        max_test,
        caption_col,
        extra_dataset,
        extra_split,
        extra_max_train,
        extra_caption_col,
    )

    train_caps_lists: list[list[str]] = []
    for ds, start, end, _, cap_col in train_slices:
        train_caps_lists.extend(_extract_caption_lists(ds, start, end, cap_col))

    test_caps_lists = _extract_caption_lists(
        test_slice[0], test_slice[1], test_slice[2], test_slice[4]
    )

    txt_enc = PlatonicTextEncoder(text_model, device="cuda")

    flat_train = [c for caps in train_caps_lists for c in caps]
    counts = [len(caps) for caps in train_caps_lists]
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)

    print(f"[{text_model}] Encoding {len(flat_train)} captions across {len(train_caps_lists)} images...")
    flat_raw = txt_enc.encode(flat_train, batch_size=512)
    flat_norm = l2_normalize(flat_raw)

    T_train_mean = np.empty((len(train_caps_lists), flat_raw.shape[1]), dtype=np.float32)
    for idx in range(len(counts)):
        T_train_mean[idx] = flat_norm[offsets[idx] : offsets[idx + 1]].mean(axis=0)

    test_first = [caps[0] for caps in test_caps_lists]
    T_test_first = txt_enc.encode(test_first, batch_size=256)

    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "T_train_all.npy", flat_raw.astype(np.float16))
    np.save(emb_dir / "T_train_offsets.npy", offsets)
    np.save(emb_dir / "T_train_mean.npy", T_train_mean)
    np.save(emb_dir / "T_test_first.npy", T_test_first)
    vol.commit()
    print(f"[{text_model}] Cached all={flat_raw.shape}, mean={T_train_mean.shape}, test={T_test_first.shape}")
    return tkey


@app.function(gpu="L4", volumes={CACHE_DIR: vol}, secrets=[hf_secret], timeout=2400)
def fit_vision_model_l4(
    model_name: str,
    poolings: list[str],
    map_types: list[str],
    text_models: list[str],
    dataset: str,
    split: str,
    max_train: int,
    max_test: int,
    caption_col: str,
    extra_dataset: str,
    extra_split: str,
    extra_max_train: int,
    extra_caption_col: str,
    batch_size: int = 64,
) -> tuple[list[dict], list[tuple[str, str, bytes]]]:
    return _run_vision_worker(
        model_name,
        poolings,
        map_types,
        text_models,
        dataset,
        split,
        max_train,
        max_test,
        caption_col,
        extra_dataset,
        extra_split,
        extra_max_train,
        extra_caption_col,
        batch_size,
    )


@app.function(gpu="A100-40GB", volumes={CACHE_DIR: vol}, secrets=[hf_secret], timeout=3600)
def fit_vision_model_a100(
    model_name: str,
    poolings: list[str],
    map_types: list[str],
    text_models: list[str],
    dataset: str,
    split: str,
    max_train: int,
    max_test: int,
    caption_col: str,
    extra_dataset: str,
    extra_split: str,
    extra_max_train: int,
    extra_caption_col: str,
    batch_size: int = 32,
) -> tuple[list[dict], list[tuple[str, str, bytes]]]:
    return _run_vision_worker(
        model_name,
        poolings,
        map_types,
        text_models,
        dataset,
        split,
        max_train,
        max_test,
        caption_col,
        extra_dataset,
        extra_split,
        extra_max_train,
        extra_caption_col,
        batch_size,
    )


@app.local_entrypoint()
def main(
    models: str = "dinov2-vitb14,dinov2-vitl14",
    poolings: str = "cls,cls+mean_patch",
    map_types: str = "orthogonal,ridge,infonce_linear,infonce_mlp",
    text_models: str = "platonic-jepa-wiki-bert-b,all-mpnet-base-v2",
    dataset: str = "lmms-lab-encoder/flickr30k",
    split: str = "test",
    max_train: int = 29000,
    max_test: int = 1000,
    caption_col: str = "caption",
    extra_dataset: str = "lmms-lab-encoder/COCO-Caption",
    extra_split: str = "val",
    extra_max_train: int = 40504,
    extra_caption_col: str = "answer",
    out_dir: str = "rotations",
    push_to_hub: str = "",
) -> None:
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    pooling_list = [p.strip() for p in poolings.split(",") if p.strip()]
    map_list = [mt.strip() for mt in map_types.split(",") if mt.strip()]
    text_list = [tm.strip() for tm in text_models.split(",") if tm.strip()]

    # Step 1: Encode all text models in parallel on L4 containers
    txt_handles = [
        (
            tm,
            prepare_text_and_cache.spawn(
                dataset,
                split,
                max_train,
                max_test,
                caption_col,
                extra_dataset,
                extra_split,
                extra_max_train,
                extra_caption_col,
                tm,
            ),
        )
        for tm in text_list
    ]
    for tm, h in txt_handles:
        h.get()
        print(f"Text embeddings ready for: {tm}")

    # Step 2: Spawn one parallel GPU container per vision model (each tests all text models)
    handles = []
    for m in model_list:
        if "7b" in m.lower():
            h = fit_vision_model_a100.spawn(
                m,
                pooling_list,
                map_list,
                text_list,
                dataset,
                split,
                max_train,
                max_test,
                caption_col,
                extra_dataset,
                extra_split,
                extra_max_train,
                extra_caption_col,
                batch_size=32,
            )
        else:
            bs = 32 if ("vitg" in m.lower() or "vith" in m.lower()) else 64
            h = fit_vision_model_l4.spawn(
                m,
                pooling_list,
                map_list,
                text_list,
                dataset,
                split,
                max_train,
                max_test,
                caption_col,
                extra_dataset,
                extra_split,
                extra_max_train,
                extra_caption_col,
                batch_size=bs,
            )
        handles.append((m, h))
        print(f"Spawned parallel Modal GPU container for: {m}")

    # Step 3: Collect all fitted .safetensors files locally (organized per text model)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for m, h in handles:
        rows, artifacts = h.get()
        all_rows.extend(rows)
        for tm, fname, data in artifacts:
            dest_dir = out_path if len(text_list) == 1 else (out_path / _sanitize(tm))
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / fname).write_bytes(data)
        print(f"Downloaded {len(artifacts)} alignment files for {m} -> {out_path}")

    (out_path / "benchmarks.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    print("\n## Benchmark Table (Copy into README.md)\n")
    print("| Text Encoder | Preset | Map | Mode | Dim | m10NN | R@1 | R@5 | R@10 |")
    print("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in all_rows:
        print(
            f"| `{r['text_model']}` | `{r['preset']}` | `{r['map']}` | `{r['mode']}` | "
            f"{r['d_img']}->{r['d_txt']} | {r['mutual_10nn']:.3f} | "
            f"{r['db_t2i_r1']:.3f} | {r['db_t2i_r5']:.3f} | {r['db_t2i_r10']:.3f} |"
        )

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=push_to_hub, exist_ok=True)
        api.upload_folder(folder_path=str(out_path), repo_id=push_to_hub)
        print(f"\nUploaded alignment pack to https://huggingface.co/{push_to_hub}")