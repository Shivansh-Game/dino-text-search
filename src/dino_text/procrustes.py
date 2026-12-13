"""Linear and residual-MLP alignment between DINO vision embeddings and text embeddings.

Pure NumPy implementation so fitting, projection (including 2-layer GELU residual MLPs),
and unit testing work without requiring PyTorch. Supports saving/loading as `.safetensors`
(recommended for Hugging Face Hub releases) and `.npz` (zero-dependency fallback).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

RotationMode = Literal["centered", "raw_cosine"]


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization."""
    arr = np.asarray(x, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    out = arr / np.maximum(norms, eps)
    return out[0] if squeeze else out


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit (matches PyTorch `F.gelu(x, approximate='tanh')`)."""
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


@dataclass
class ProcrustesRotation:
    """Stores a linear or residual-MLP alignment map between vision (DINO) and text space.

    Attributes:
        R: Linear map of shape ``(d_img, d_txt)`` (orthogonal, ridge, InfoNCE linear, or MLP skip).
        mu_v: Vision mean of shape ``(d_img,)`` (zeros in ``raw_cosine`` mode).
        mu_t: Text mean of shape ``(d_txt,)``.
        mode: ``"centered"`` (requires centered DINO vectors) or ``"raw_cosine"``
              (zero-migration drop-in for raw L2-normalized DINO indexes).
        metadata: Optional dictionary describing vision model, pooling, text model, and fit set.
        W1, b1, W2, b2: Optional residual 2-layer GELU MLP weights (pure-NumPy inference).
    """

    R: np.ndarray
    mu_v: np.ndarray
    mu_t: np.ndarray
    mode: RotationMode = "centered"
    metadata: dict[str, str] = field(default_factory=dict)
    W1: np.ndarray | None = None
    b1: np.ndarray | None = None
    W2: np.ndarray | None = None
    b2: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=np.float32)
        self.mu_v = np.asarray(self.mu_v, dtype=np.float32).reshape(-1)
        self.mu_t = np.asarray(self.mu_t, dtype=np.float32).reshape(-1)
        if self.R.ndim != 2:
            raise ValueError(f"Expected 2D matrix R, got shape {self.R.shape}")
        if self.R.shape[0] != self.mu_v.shape[0]:
            raise ValueError(
                f"R.shape[0]={self.R.shape[0]} does not match mu_v.shape[0]={self.mu_v.shape[0]}"
            )
        if self.R.shape[1] != self.mu_t.shape[0]:
            raise ValueError(
                f"R.shape[1]={self.R.shape[1]} does not match mu_t.shape[0]={self.mu_t.shape[0]}"
            )
        if self.mode not in ("centered", "raw_cosine"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")

        mlp_parts = (self.W1, self.b1, self.W2, self.b2)
        if any(p is not None for p in mlp_parts):
            if not all(p is not None for p in mlp_parts):
                raise ValueError("All four MLP tensors (W1, b1, W2, b2) must be provided together.")
            self.W1 = np.asarray(self.W1, dtype=np.float32)
            self.b1 = np.asarray(self.b1, dtype=np.float32).reshape(-1)
            self.W2 = np.asarray(self.W2, dtype=np.float32)
            self.b2 = np.asarray(self.b2, dtype=np.float32).reshape(-1)

    @property
    def is_mlp(self) -> bool:
        return self.W1 is not None

    @property
    def d_img(self) -> int:
        return int(self.R.shape[0])

    @property
    def d_txt(self) -> int:
        return int(self.R.shape[1])

    def prepare_images(self, V: np.ndarray) -> np.ndarray:
        """Prepare DINO image embeddings according to this alignment's mode."""
        arr = np.asarray(V, dtype=np.float32)
        if self.mode == "centered":
            arr = arr - self.mu_v
        return l2_normalize(arr)

    def project_text_to_dino(self, T: np.ndarray) -> np.ndarray:
        """Map text embeddings into DINO vector-DB space (L2-normalized)."""
        t_norm = l2_normalize(np.asarray(T, dtype=np.float32) - self.mu_t)
        q_dino = t_norm @ self.R.T
        if self.W1 is not None and self.b1 is not None and self.W2 is not None and self.b2 is not None:
            h = _gelu(t_norm @ self.W1.T + self.b1)
            q_dino = q_dino + (h @ self.W2.T + self.b2)
        return l2_normalize(q_dino)

    def project_dino_to_text(self, V: np.ndarray) -> np.ndarray:
        """Map DINO image embeddings into the shared text subspace (L2-normalized)."""
        v_norm = self.prepare_images(V)
        v_txt = v_norm @ self.R
        return l2_normalize(v_txt)

    def save(self, path: str | Path) -> Path:
        """Save alignment weights and metadata to `.safetensors` or `.npz`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {str(k): str(v) for k, v in self.metadata.items()}
        meta["mode"] = self.mode
        meta["adapter_type"] = "mlp" if self.is_mlp else "linear"

        tensors: dict[str, np.ndarray] = {
            "R": self.R,
            "mu_v": self.mu_v,
            "mu_t": self.mu_t,
        }
        if self.is_mlp:
            tensors["W1"] = self.W1  # type: ignore[assignment]
            tensors["b1"] = self.b1  # type: ignore[assignment]
            tensors["W2"] = self.W2  # type: ignore[assignment]
            tensors["b2"] = self.b2  # type: ignore[assignment]

        if out_path.suffix == ".safetensors":
            try:
                from safetensors.numpy import save_file
            except ImportError as exc:
                raise ImportError(
                    "Saving to .safetensors requires the `safetensors` package "
                    "(install with `pip install dino-text-search[hf]`), or use a `.npz` path."
                ) from exc
            save_file(tensors, str(out_path), metadata=meta)
        elif out_path.suffix == ".npz":
            np.savez(out_path, metadata_json=np.array(json.dumps(meta)), **tensors)
        else:
            raise ValueError(
                f"Unsupported file extension {out_path.suffix!r}; use '.safetensors' or '.npz'."
            )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "ProcrustesRotation":
        """Load a saved linear or MLP alignment from `.safetensors` or `.npz`."""
        in_path = Path(path)
        W1 = b1 = W2 = b2 = None
        if in_path.suffix == ".safetensors":
            try:
                from safetensors import safe_open
            except ImportError as exc:
                raise ImportError(
                    "Loading .safetensors requires the `safetensors` package "
                    "(install with `pip install dino-text-search[hf]`)."
                ) from exc
            with safe_open(str(in_path), framework="numpy") as f:
                keys = set(f.keys())
                R = f.get_tensor("R")
                mu_v = f.get_tensor("mu_v")
                mu_t = f.get_tensor("mu_t")
                if "W1" in keys:
                    W1 = f.get_tensor("W1")
                    b1 = f.get_tensor("b1")
                    W2 = f.get_tensor("W2")
                    b2 = f.get_tensor("b2")
                raw_meta = dict(f.metadata() or {})
        elif in_path.suffix == ".npz":
            data = np.load(in_path, allow_pickle=False)
            R = data["R"]
            mu_v = data["mu_v"]
            mu_t = data["mu_t"]
            if "W1" in data.files:
                W1 = data["W1"]
                b1 = data["b1"]
                W2 = data["W2"]
                b2 = data["b2"]
            raw_meta = json.loads(str(data["metadata_json"].item()))
        else:
            raise ValueError(
                f"Unsupported file extension {in_path.suffix!r}; use '.safetensors' or '.npz'."
            )

        mode: RotationMode = raw_meta.pop("mode", "centered")  # type: ignore[assignment]
        return cls(
            R=R,
            mu_v=mu_v,
            mu_t=mu_t,
            mode=mode,
            metadata=raw_meta,
            W1=W1,
            b1=b1,
            W2=W2,
            b2=b2,
        )


def fit_rotation(
    V: np.ndarray,
    T: np.ndarray,
    mode: RotationMode = "centered",
    metadata: dict[str, Any] | None = None,
) -> ProcrustesRotation:
    """Fit an orthogonal/orthonormal Procrustes map from paired DINO and text embeddings."""
    V_arr = np.asarray(V, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    if V_arr.ndim != 2 or T_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays V and T, got {V_arr.shape} and {T_arr.shape}")
    if V_arr.shape[0] != T_arr.shape[0]:
        raise ValueError(
            f"Mismatched pair counts: V has {V_arr.shape[0]} rows, T has {T_arr.shape[0]} rows"
        )
    if V_arr.shape[0] < 2:
        raise ValueError("Need at least 2 paired samples to fit a rotation.")

    mu_t = T_arr.mean(axis=0)
    Tn = l2_normalize(T_arr - mu_t).astype(np.float64)

    if mode == "centered":
        mu_v = V_arr.mean(axis=0)
        Vn = l2_normalize(V_arr - mu_v).astype(np.float64)
    elif mode == "raw_cosine":
        mu_v = np.zeros(V_arr.shape[1], dtype=np.float64)
        Vn = l2_normalize(V_arr).astype(np.float64)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    cross = Vn.T @ Tn  # (d_img, d_txt)
    U, _, Vt = np.linalg.svd(cross, full_matrices=False)
    R = (U @ Vt).astype(np.float32)

    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    meta.setdefault("num_pairs", str(V_arr.shape[0]))
    meta.setdefault("d_img", str(V_arr.shape[1]))
    meta.setdefault("d_txt", str(T_arr.shape[1]))

    return ProcrustesRotation(
        R=R,
        mu_v=mu_v.astype(np.float32),
        mu_t=mu_t.astype(np.float32),
        mode=mode,
        metadata=meta,
    )