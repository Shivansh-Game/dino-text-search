"""Unit tests for Orthogonal Procrustes alignment, serialization, and retrieval metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dino_text.eval import evaluate_retrieval, mutual_knn
from dino_text.procrustes import ProcrustesRotation, fit_rotation, l2_normalize
from dino_text.query import DinoTextQuery


class _MockTextEncoder:
    """Deterministic mock encoder for testing DinoTextQuery without Hugging Face downloads."""

    def __init__(self, lookup: dict[str, np.ndarray]) -> None:
        self._lookup = lookup

    def encode(self, texts, batch_size: int = 128) -> np.ndarray:
        return np.stack([self._lookup[t] for t in texts], axis=0).astype(np.float32)


class TestProcrustesAlignment(unittest.TestCase):
    def test_exact_square_orthogonal_recovery(self) -> None:
        rng = np.random.default_rng(0)
        n, d = 300, 32
        V = rng.standard_normal((n, d)).astype(np.float32) + 1.5
        Q_true, _ = np.linalg.qr(rng.standard_normal((d, d)))
        Q_true = Q_true.astype(np.float32)

        # True text space is a pure rotation of centered, normalized V plus a shift
        T = l2_normalize(V - V.mean(0)) @ Q_true + 0.75

        rot = fit_rotation(V, T, mode="centered")
        # R must be orthogonal: R.T @ R == I
        np.testing.assert_allclose(rot.R.T @ rot.R, np.eye(d), atol=1e-4)
        # Recovered rotation should match Q_true up to float32 precision
        np.testing.assert_allclose(rot.R, Q_true, atol=1e-4)

        metrics = evaluate_retrieval(V, T, rot, search_space="dino_db")
        self.assertAlmostEqual(metrics["text_to_image"]["R@1"], 1.0, places=5)
        self.assertAlmostEqual(metrics["image_to_text"]["R@1"], 1.0, places=5)

    def test_rectangular_dimensions_dino_wider_than_text(self) -> None:
        """Simulates DINOv2-g (1536) or cls+mean_patch (1536) -> BERT-B (768)."""
        rng = np.random.default_rng(1)
        n, d_img, d_txt = 250, 64, 32
        Z = l2_normalize(rng.standard_normal((n, d_txt)).astype(np.float32))
        Q, _ = np.linalg.qr(rng.standard_normal((d_img, d_txt)))
        V = (Z @ Q.T).astype(np.float32)
        T = Z.copy()

        rot = fit_rotation(V, T, mode="centered")
        self.assertEqual(rot.R.shape, (d_img, d_txt))
        np.testing.assert_allclose(rot.R.T @ rot.R, np.eye(d_txt), atol=1e-4)

        m_dino = evaluate_retrieval(V, T, rot, search_space="dino_db")
        m_txt = evaluate_retrieval(V, T, rot, search_space="text_space")
        self.assertGreater(m_dino["text_to_image"]["R@1"], 0.99)
        self.assertGreater(m_txt["text_to_image"]["R@1"], 0.99)

    def test_raw_cosine_mode_leaves_mu_v_zero(self) -> None:
        rng = np.random.default_rng(2)
        n, d = 200, 24
        V = rng.standard_normal((n, d)).astype(np.float32) + 2.0
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        T = l2_normalize(V) @ Q.astype(np.float32)

        rot = fit_rotation(V, T, mode="raw_cosine")
        np.testing.assert_array_equal(rot.mu_v, np.zeros(d, dtype=np.float32))
        metrics = evaluate_retrieval(V, T, rot, search_space="dino_db")
        self.assertGreater(metrics["text_to_image"]["R@1"], 0.99)

    def test_npz_save_and_load_roundtrip(self) -> None:
        rng = np.random.default_rng(3)
        V = rng.standard_normal((100, 16)).astype(np.float32)
        T = rng.standard_normal((100, 12)).astype(np.float32)
        rot = fit_rotation(V, T, mode="raw_cosine", metadata={"vision_model": "dinov2-vitb14"})

        with tempfile.TemporaryDirectory() as tmp:
            p = rot.save(Path(tmp) / "test_rot.npz")
            loaded = ProcrustesRotation.load(p)

        np.testing.assert_allclose(loaded.R, rot.R)
        np.testing.assert_allclose(loaded.mu_v, rot.mu_v)
        np.testing.assert_allclose(loaded.mu_t, rot.mu_t)
        self.assertEqual(loaded.mode, "raw_cosine")
        self.assertEqual(loaded.metadata["vision_model"], "dinov2-vitb14")

    def test_dino_text_query_single_and_batch(self) -> None:
        rng = np.random.default_rng(4)
        n, d = 120, 16
        V = rng.standard_normal((n, d)).astype(np.float32)
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        T = l2_normalize(V) @ Q.astype(np.float32)

        rot = fit_rotation(V, T, mode="raw_cosine")
        mock_enc = _MockTextEncoder({"cat": T[0], "dog": T[1]})
        q_api = DinoTextQuery(rotation=rot, text_encoder=mock_enc)

        q_single = q_api.encode("cat")
        self.assertEqual(q_single.shape, (d,))
        self.assertAlmostEqual(float(np.linalg.norm(q_single)), 1.0, places=5)

        q_batch = q_api.encode(["cat", "dog"])
        self.assertEqual(q_batch.shape, (2, d))
        # Query "cat" must retrieve V[0] first in raw cosine space
        db = l2_normalize(V)
        self.assertEqual(int(np.argmax(db @ q_single)), 0)

    def test_mutual_knn_identical_spaces_is_one(self) -> None:
        rng = np.random.default_rng(5)
        X = rng.standard_normal((80, 16)).astype(np.float32)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        Y = X @ Q.astype(np.float32)
        self.assertAlmostEqual(mutual_knn(X, Y, k=10), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
