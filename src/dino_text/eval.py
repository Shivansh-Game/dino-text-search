"""Retrieval and Platonic alignment metrics (pure NumPy)."""

from __future__ import annotations

import numpy as np

from .procrustes import ProcrustesRotation, l2_normalize


def _recall_metrics(sim: np.ndarray) -> dict[str, float]:
    """Compute R@1, R@5, R@10, MRR, and Median Rank from a square similarity matrix."""
    n = sim.shape[0]
    diag = np.diag(sim)[:, None]
    # Rank is 1 + number of items strictly more similar than the true match
    ranks = (sim > diag).sum(axis=1) + 1
    return {
        "R@1": float(np.mean(ranks <= 1)),
        "R@5": float(np.mean(ranks <= 5)),
        "R@10": float(np.mean(ranks <= 10)),
        "MRR": float(np.mean(1.0 / ranks)),
        "MedR": float(np.median(ranks)),
        "N": float(n),
    }


def evaluate_retrieval(
    V_test: np.ndarray,
    T_test: np.ndarray,
    rotation: ProcrustesRotation,
    search_space: str = "dino_db",
) -> dict[str, dict[str, float]]:
    """Evaluate text-to-image and image-to-text retrieval on paired test embeddings.

    Args:
        V_test: Test DINO embeddings of shape ``(N, d_img)``.
        T_test: Test Platonic JEPA embeddings of shape ``(N, d_txt)``.
        rotation: Fitted :class:`ProcrustesRotation`.
        search_space:
            - ``"dino_db"``: Query the DINO index directly (matches real production DB usage).
            - ``"text_space"``: Project DINO into the shared ``d_txt`` subspace and score there.

    Returns:
        Dictionary with ``"text_to_image"`` and ``"image_to_text"`` metric dicts,
        plus ``"mean_cosine"`` between matched pairs.
    """
    if search_space == "dino_db":
        V_eval = rotation.prepare_images(V_test)
        T_eval = rotation.project_text_to_dino(T_test)
    elif search_space == "text_space":
        V_eval = rotation.project_dino_to_text(V_test)
        T_eval = l2_normalize(np.asarray(T_test, dtype=np.float32) - rotation.mu_t)
    else:
        raise ValueError(f"Unsupported search_space: {search_space!r}")

    sim_t2i = T_eval @ V_eval.T  # row i = text query i against all images
    sim_i2t = sim_t2i.T          # row i = image i against all captions

    return {
        "text_to_image": _recall_metrics(sim_t2i),
        "image_to_text": _recall_metrics(sim_i2t),
        "mean_cosine": {"value": float(np.mean(np.diag(sim_t2i)))},
    }


def mutual_knn(V: np.ndarray, T: np.ndarray, k: int = 10) -> float:
    """Compute fit-free mutual k-NN alignment (Huh et al., 2024; Balestriero & LeCun, 2026)."""
    Vn = l2_normalize(np.asarray(V, dtype=np.float32))
    Tn = l2_normalize(np.asarray(T, dtype=np.float32))
    n = Vn.shape[0]
    if n <= k:
        raise ValueError(f"Need more samples ({n}) than k ({k}) for mutual k-NN.")

    sim_v = Vn @ Vn.T
    sim_t = Tn @ Tn.T
    np.fill_diagonal(sim_v, -np.inf)
    np.fill_diagonal(sim_t, -np.inf)

    nn_v = np.argpartition(-sim_v, kth=k, axis=1)[:, :k]
    nn_t = np.argpartition(-sim_t, kth=k, axis=1)[:, :k]

    overlaps = [len(set(nn_v[i]).intersection(nn_t[i])) / k for i in range(n)]
    return float(np.mean(overlaps))
