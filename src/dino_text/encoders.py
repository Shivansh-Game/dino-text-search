"""Frozen DINOv2/DINOv3 vision encoders and text encoders (Hugging Face).

Requires the optional `[hf]` dependencies: `pip install dino-text-search[hf]`.
"""

from __future__ import annotations

from typing import Iterable, Literal, Sequence

import numpy as np

PoolingMode = Literal["cls", "cls+mean_patch"]
TextPoolingMode = Literal["cls", "mean"]

# Standard DINOv2 and DINOv3 Hugging Face checkpoints
VISION_PRESETS: dict[str, str] = {
    "dinov2-vits14": "facebook/dinov2-small",
    "dinov2-vitb14": "facebook/dinov2-base",
    "dinov2-vitl14": "facebook/dinov2-large",
    "dinov2-vitg14": "facebook/dinov2-giant",
    # DINOv3 checkpoints on Hugging Face (gated; accept Meta's license & set HF_TOKEN)
    "dinov3-vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3-vith16plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    "dinov3-vit7b16": "facebook/dinov3-vit7b16-pretrain-lvd1689m",
}

# Supported frozen text encoders: preset -> (repo_id, subfolder, pooling)
TEXT_PRESETS: dict[str, tuple[str, str | None, TextPoolingMode, int]] = {
    # 109M BERT-B Platonic JEPA (Balestriero & LeCun, Nov 2026; model card max_length=64)
    "platonic-jepa-wiki-bert-b": ("galilai-group/platonic-captioner-photo", "text_jepa", "cls", 64),
    # 335M BERT-L Platonic JEPA (Balestriero & LeCun, Nov 2026; model card max_length=64)
    "platonic-jepa-wiki-bert-l": ("galilai-group/platonic-jepa-wiki-bert-l", None, "cls", 64),
    # 109M MPNet sentence encoder (official sentence-transformers max_seq_length=384)
    "all-mpnet-base-v2": ("sentence-transformers/all-mpnet-base-v2", None, "mean", 384),
}


def _require_hf() -> tuple:
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Using pretrained Hugging Face encoders requires PyTorch and transformers. "
            "Install with: pip install 'dino-text-search[hf]'"
        ) from exc
    return torch, AutoImageProcessor, AutoModel, AutoTokenizer


def _resolve_device(device: str | None = None) -> str:
    torch, _, _, _ = _require_hf()
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PlatonicTextEncoder:
    """Wrapper around a frozen text encoder (Platonic JEPA or sentence encoder).

    Automatically applies ``[CLS]`` pooling (``add_pooling_layer=False``, ``max_length=64``)
    for Platonic JEPA presets and attention-masked mean pooling for ``all-mpnet-base-v2``.
    """

    def __init__(
        self,
        model_name_or_preset: str = "platonic-jepa-wiki-bert-b",
        subfolder: str | None = None,
        device: str | None = None,
        max_length: int | None = None,
        pooling: TextPoolingMode | None = None,
    ) -> None:
        torch, _, AutoModel, AutoTokenizer = _require_hf()
        if model_name_or_preset in TEXT_PRESETS:
            repo_id, default_sub, default_pool, default_len = TEXT_PRESETS[model_name_or_preset]
            subfolder = subfolder if subfolder is not None else default_sub
            pooling = pooling if pooling is not None else default_pool
            max_length = max_length if max_length is not None else default_len
        else:
            repo_id = model_name_or_preset
            pooling = pooling or ("mean" if "mpnet" in repo_id.lower() else "cls")
            max_length = max_length if max_length is not None else (384 if pooling == "mean" else 64)

        self.repo_id = repo_id
        self.subfolder = subfolder
        self.pooling: TextPoolingMode = pooling
        self.max_length = max_length
        self.device = _resolve_device(device)

        kwargs = {"subfolder": subfolder} if subfolder else {}
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, **kwargs)
        model_kwargs = dict(kwargs)
        if self.pooling == "cls":
            model_kwargs["add_pooling_layer"] = False
        self.model = AutoModel.from_pretrained(repo_id, **model_kwargs).to(self.device).eval()
        self._torch = torch

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Encode a list of strings into ``(N, d_txt)`` float32 NumPy embeddings."""
        torch = self._torch
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                if self.pooling == "mean":
                    mask = inputs["attention_mask"].unsqueeze(-1).type_as(hidden)
                    out = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                else:
                    out = hidden[:, 0]
                chunks.append(out.float().cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)


class DinoVisionEncoder:
    """Wrapper around a frozen DINOv2 or DINOv3 vision encoder.

    Supports ``pooling="cls"`` (standard for most existing DINO indexes) and
    ``pooling="cls+mean_patch"`` (unit-L2-normalized per block before concatenation
    so neither block dominates the dot product, matching Balestriero & LeCun Appendix C).
    """

    def __init__(
        self,
        model_name_or_preset: str = "dinov2-vitb14",
        pooling: PoolingMode = "cls",
        device: str | None = None,
        normalize_blocks: bool = True,
    ) -> None:
        torch, AutoImageProcessor, AutoModel, _ = _require_hf()
        self.model_id = VISION_PRESETS.get(model_name_or_preset, model_name_or_preset)
        if pooling not in ("cls", "cls+mean_patch"):
            raise ValueError(f"Unsupported pooling mode: {pooling!r}")
        self.pooling = pooling
        self.normalize_blocks = normalize_blocks
        self.device = _resolve_device(device)

        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = (
            AutoModel.from_pretrained(self.model_id, torch_dtype=dtype)
            .to(self.device)
            .eval()
        )
        self._num_register_tokens = int(getattr(self.model.config, "num_register_tokens", 0))
        self._torch = torch

    def encode(self, images: Iterable, batch_size: int = 64) -> np.ndarray:
        """Encode PIL images into ``(N, d_img)`` float32 NumPy embeddings."""
        torch = self._torch
        F = torch.nn.functional
        imgs = [img.convert("RGB") for img in images]
        chunks: list[np.ndarray] = []
        patch_start = 1 + self._num_register_tokens

        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                batch = imgs[i : i + batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                hidden = self.model(**inputs).last_hidden_state.float()
                cls_tok = hidden[:, 0]
                if self.pooling == "cls":
                    feat = cls_tok
                else:
                    mean_patch = hidden[:, patch_start:].mean(dim=1)
                    if self.normalize_blocks:
                        cls_tok = F.normalize(cls_tok, dim=-1)
                        mean_patch = F.normalize(mean_patch, dim=-1)
                    feat = torch.cat([cls_tok, mean_patch], dim=-1)
                chunks.append(feat.cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)