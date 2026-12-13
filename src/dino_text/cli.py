"""Command-line tool to fit and evaluate a custom Procrustes rotation from .npy embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .eval import evaluate_retrieval, mutual_knn
from .procrustes import fit_rotation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fit an orthogonal Procrustes rotation between DINO and Platonic JEPA embeddings."
    )
    parser.add_argument("--vision", required=True, help="Path to vision embeddings (.npy, shape N x d_img)")
    parser.add_argument("--text", required=True, help="Path to text embeddings (.npy, shape N x d_txt)")
    parser.add_argument("--out", required=True, help="Output file (.safetensors or .npz)")
    parser.add_argument(
        "--mode",
        choices=["centered", "raw_cosine"],
        default="raw_cosine",
        help="centered (best accuracy) or raw_cosine (zero-migration drop-in for raw DINO DBs)",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Holdout fraction for evaluation")
    parser.add_argument("--vision-model", default="custom", help="Metadata tag for vision encoder")
    parser.add_argument("--text-model", default="platonic-jepa-wiki-bert-b", help="Metadata tag for text encoder")
    parser.add_argument("--pooling", default="cls", help="Metadata tag for vision pooling")
    args = parser.parse_args(argv)

    V = np.load(args.vision).astype(np.float32)
    T = np.load(args.text).astype(np.float32)
    if V.shape[0] != T.shape[0]:
        raise SystemExit(f"Row mismatch: vision={V.shape}, text={T.shape}")

    n = V.shape[0]
    n_val = max(1, int(n * args.val_fraction)) if args.val_fraction > 0 else 0
    if n_val >= n - 2:
        n_val = 0

    V_train, T_train = V[: n - n_val], T[: n - n_val]
    rot = fit_rotation(
        V_train,
        T_train,
        mode=args.mode,
        metadata={
            "vision_model": args.vision_model,
            "text_model": args.text_model,
            "pooling": args.pooling,
        },
    )
    saved = rot.save(Path(args.out))
    print(f"Saved {args.mode} rotation {rot.R.shape} -> {saved}")

    if n_val >= 20:
        V_val, T_val = V[n - n_val :], T[n - n_val :]
        m = evaluate_retrieval(V_val, T_val, rot, search_space="dino_db")
        mknn = mutual_knn(V_val[: min(1000, n_val)], T_val[: min(1000, n_val)], k=10)
        t2i = m["text_to_image"]
        i2t = m["image_to_text"]
        print(
            f"Validation (N={n_val}, mutual 10-NN={mknn:.3f}, mean_cos={m['mean_cosine']['value']:.3f}):\n"
            f"  Text -> Image: R@1={t2i['R@1']:.3f}  R@5={t2i['R@5']:.3f}  R@10={t2i['R@10']:.3f}  MRR={t2i['MRR']:.3f}\n"
            f"  Image -> Text: R@1={i2t['R@1']:.3f}  R@5={i2t['R@5']:.3f}  R@10={i2t['R@10']:.3f}  MRR={i2t['MRR']:.3f}"
        )


if __name__ == "__main__":
    main()
