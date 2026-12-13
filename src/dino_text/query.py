"""3-line user API for querying an existing DINOv2/DINOv3 vector DB with text."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .encoders import PlatonicTextEncoder
from .procrustes import ProcrustesRotation, RotationMode

MapType = Literal["infonce_mlp", "infonce_linear", "ridge", "orthogonal"]

# Set to "Shivansh-1127581/dino-text-rotations" once published
DEFAULT_HUB_REPO: str | None = "Shivansh-1127581/dino-text-rotations"


def resolve_hub_filename(
    preset: str = "dinov2-vitb14-cls",
    mode: RotationMode = "raw_cosine",
    map_type: MapType = "infonce_linear",
    filename: str | None = None,
) -> str:
    """Build the canonical `.safetensors` filename for a Hugging Face Hub pack."""
    if filename:
        return filename
    return f"{preset}_{map_type}_{mode}.safetensors"


class DinoTextQuery:
    """Encode text queries directly into an existing DINOv2/DINOv3 embedding space.

    Example (Hugging Face Hub pack)::

        from dino_text import DinoTextQuery

        enc = DinoTextQuery.from_hub(preset="dinov2-vitb14-cls")
        q = enc.encode("a golden retriever running on a beach")  # shape (768,)
    """

    def __init__(
        self,
        rotation: ProcrustesRotation,
        text_encoder: PlatonicTextEncoder | None = None,
        text_model: str | None = None,
        device: str | None = None,
    ) -> None:
        self.rotation = rotation
        if text_encoder is not None:
            self.text_encoder = text_encoder
        else:
            model_name = text_model or rotation.metadata.get(
                "text_model", "platonic-jepa-wiki-bert-b"
            )
            subfolder = rotation.metadata.get("text_subfolder") or None
            self.text_encoder = PlatonicTextEncoder(
                model_name_or_preset=model_name,
                subfolder=subfolder,
                device=device,
            )

    @classmethod
    def from_file(
        cls,
        rotation_path: str | Path,
        text_model: str | None = None,
        device: str | None = None,
    ) -> "DinoTextQuery":
        """Load a pre-fitted `.safetensors` or `.npz` alignment file from disk."""
        rot = ProcrustesRotation.load(rotation_path)
        return cls(rotation=rot, text_model=text_model, device=device)

    @classmethod
    def from_hub(
        cls,
        repo_id: str | None = None,
        preset: str = "dinov2-vitb14-cls",
        mode: RotationMode = "raw_cosine",
        map_type: MapType = "infonce_mlp",
        filename: str | None = None,
        revision: str | None = None,
        device: str | None = None,
    ) -> "DinoTextQuery":
        """Download a pre-fitted alignment matrix or MLP adapter from Hugging Face Hub.

        Defaults to ``{preset}_{map_type}_{mode}.safetensors`` (with ``map_type="infonce_mlp"``
        for highest accuracy), falling back cleanly to ``ridge`` or legacy naming if needed.
        """
        target_repo = repo_id or DEFAULT_HUB_REPO
        if not target_repo:
            raise ValueError(
                "Please pass `repo_id='<username>/<repo>'` (or set `DEFAULT_HUB_REPO` in query.py)."
            )

        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import EntryNotFoundError
        except ImportError as exc:
            raise ImportError(
                "Loading from Hugging Face Hub requires `huggingface_hub`. "
                "Install with: pip install 'dino-text-search[hf]'"
            ) from exc

        fname = resolve_hub_filename(
            preset=preset, mode=mode, map_type=map_type, filename=filename
        )
        try:
            local_path = hf_hub_download(repo_id=target_repo, filename=fname, revision=revision)
        except EntryNotFoundError:
            if filename is not None:
                raise
            local_path = None
            for fallback in (
                f"{preset}_ridge_{mode}.safetensors",
                f"{preset}_orthogonal_{mode}.safetensors",
                f"{preset}_{mode}.safetensors",
            ):
                if fallback == fname:
                    continue
                try:
                    local_path = hf_hub_download(
                        repo_id=target_repo, filename=fallback, revision=revision
                    )
                    break
                except EntryNotFoundError:
                    continue
            if local_path is None:
                raise
        return cls.from_file(local_path, device=device)

    def encode(self, query: str | Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Encode one string or a list of strings into DINO vector-DB space."""
        single = isinstance(query, str)
        texts = [query] if single else list(query)
        t_emb = self.text_encoder.encode(texts, batch_size=batch_size)
        q_dino = self.rotation.project_text_to_dino(t_emb)
        return q_dino[0] if single else q_dino

    def prepare_db_images(self, V: np.ndarray) -> np.ndarray:
        """Optionally preprocess DINO image vectors to match this alignment's mode."""
        return self.rotation.prepare_images(V)