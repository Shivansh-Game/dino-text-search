#!/usr/bin/env python3
"""Toy demo for dino-text-search.

Two modes:
  1) --synthetic (default): Zero-download, pure-NumPy demo that runs in <2 seconds.
     Simulates a raw DINOv2 (768-D) vector DB and a text space related by an unknown
     orthogonal rotation + modality-specific nuisance, fits both `centered` and
     `raw_cosine` rotations, and runs text queries against the DB.

  2) --live: Uses real Hugging Face models (`dinov2-vitb14` + `all-mpnet-base-v2`) on a
     small slice of Parquet-native Flickr30k (`lmms-lab-encoder/flickr30k`). Pass
     `--from-hub` to query with your pre-fitted InfoNCE pack from Hugging Face Hub,
     or omit it to fit a quick local rotation on the fly.

Examples:
    python examples/toy_demo.py --synthetic
    python examples/toy_demo.py --live --from-hub --num-pairs 500 --query "a dog running on the beach"
    python examples/toy_demo.py --live --num-pairs 1500 --query "a dog running on the beach"
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from dino_text.eval import evaluate_retrieval, mutual_knn
from dino_text.procrustes import ProcrustesRotation, fit_rotation, l2_normalize


def _random_orthogonal(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random matrix with orthonormal columns (if d_in >= d_out) or rows."""
    mat = rng.standard_normal((d_in, d_out))
    q, _ = np.linalg.qr(mat if d_in >= d_out else mat.T)
    return (q if d_in >= d_out else q.T).astype(np.float32)


def run_synthetic_demo() -> None:
    print("=== dino-text-search: Synthetic Toy Demo (Pure NumPy, Offline) ===\n")
    rng = np.random.default_rng(42)

    d_world = 64
    d_dino = 768
    d_txt = 768
    n_train, n_test = 1600, 400
    n_total = n_train + n_test

    scene_names = [
        "golden retriever on a sunny beach",
        "red sports car driving in the rain",
        "snowy mountain peak at sunrise",
        "espresso cup on a wooden cafe table",
        "cyclist riding down a city street",
        "sailboats docked in a quiet harbor",
        "cat sleeping on a warm windowsill",
        "crowd watching a night concert",
        "hiker crossing a forest suspension bridge",
        "fresh pizza coming out of a brick oven",
        "train arriving at a misty station",
        "surfer catching a tall ocean wave",
        "child flying a red kite in a park",
        "chef chopping vegetables in a kitchen",
        "hot air balloons over a desert valley",
        "owl perched on a pine branch at dusk",
        "skateboarder jumping over concrete stairs",
        "rainy neon alley in downtown Tokyo",
        "vintage bookstore with wooden ladders",
        "kayaker paddling across a calm lake",
    ]

    concept_centers = l2_normalize(rng.standard_normal((len(scene_names), d_world)))
    labels = rng.integers(0, len(scene_names), size=n_total)
    Z = l2_normalize(concept_centers[labels] + 0.55 * rng.standard_normal((n_total, d_world)))

    Q_dino = _random_orthogonal(d_world, d_dino, rng)
    Q_txt = _random_orthogonal(d_world, d_txt, rng)

    dino_mean_shift = 0.60 * l2_normalize(rng.standard_normal((1, d_dino))).astype(np.float32)
    visual_nuisance = 0.35 * l2_normalize(rng.standard_normal((n_total, d_dino))).astype(np.float32)
    text_nuisance = 0.35 * l2_normalize(rng.standard_normal((n_total, d_txt))).astype(np.float32)

    V_all = (Z @ Q_dino) + dino_mean_shift + visual_nuisance
    T_all = (Z @ Q_txt) + text_nuisance

    V_train, T_train = V_all[:n_train], T_all[:n_train]
    V_test, T_test = V_all[n_train:], T_all[n_train:]
    test_labels = labels[n_train:]

    mknn = mutual_knn(V_test, T_test, k=10)
    print(f"Fit-free alignment (mutual 10-NN on {n_test} held-out pairs): {mknn:.3f} (chance: {10/n_test:.3f})")

    raw_sim = l2_normalize(T_test) @ l2_normalize(V_test).T
    raw_r1 = float(np.mean(np.argmax(raw_sim, axis=1) == np.arange(n_test)))
    print(f"Before rotation  (raw cosine T->I R@1):                     {raw_r1:.3f}\n")

    for mode in ("centered", "raw_cosine"):
        rot = fit_rotation(
            V_train,
            T_train,
            mode=mode,
            metadata={"vision_model": "synthetic-dinov2-vitb14", "text_model": "synthetic-text"},
        )
        metrics = evaluate_retrieval(V_test, T_test, rot, search_space="dino_db")
        t2i = metrics["text_to_image"]
        i2t = metrics["image_to_text"]
        print(
            f"[{mode:10s}] T->I R@1={t2i['R@1']:.3f}  R@5={t2i['R@5']:.3f}  MRR={t2i['MRR']:.3f} | "
            f"I->T R@1={i2t['R@1']:.3f}  mean_cos={metrics['mean_cosine']['value']:.3f}"
        )

    rot_dropin = fit_rotation(V_train, T_train, mode="raw_cosine")
    with tempfile.TemporaryDirectory() as tmp:
        path = rot_dropin.save(Path(tmp) / "synthetic_raw_cosine.npz")
        loaded = ProcrustesRotation.load(path)

    existing_dino_db = l2_normalize(V_test)
    print("\n--- Simulated Text Search Against Untouched Raw DINO DB (Top-3 Hits) ---")
    for query_idx in (0, 3, 7):
        q_vec = loaded.project_text_to_dino(T_test[query_idx : query_idx + 1])[0]
        scores = existing_dino_db @ q_vec
        top3 = np.argsort(-scores)[:3]
        gt_scene = scene_names[test_labels[query_idx]]
        print(f'\nQuery #{query_idx} (true scene: "{gt_scene}"):')
        for rank, img_idx in enumerate(top3, start=1):
            marker = " <-- exact image" if img_idx == query_idx else ""
            print(
                f"  #{rank}  img_{img_idx:03d}  cos={scores[img_idx]:.3f}  "
                f'scene="{scene_names[test_labels[img_idx]]}"{marker}'
            )


def run_live_demo(
    vision_model: str,
    pooling: str,
    text_model: str,
    dataset_name: str,
    num_pairs: int,
    query: str,
    from_hub: bool,
    hub_repo: str | None,
    map_type: str,
    save_path: str | None,
) -> None:
    from datasets import load_dataset

    from dino_text.encoders import DinoVisionEncoder, PlatonicTextEncoder
    from dino_text.query import DinoTextQuery

    print(f"=== dino-text-search: Live Demo ({vision_model} | {pooling}) ===")
    ds = load_dataset(dataset_name, split="test")
    n = min(len(ds), num_pairs)

    images, captions = [], []
    for i in range(n):
        row = ds[i]
        cap = row["caption"][0] if isinstance(row["caption"], list) else row["caption"]
        images.append(row["image"])
        captions.append(str(cap))

    vis_enc = DinoVisionEncoder(vision_model, pooling=pooling)  # type: ignore[arg-type]
    print(f"Encoding {n} images with {vis_enc.model_id} ({pooling})...")
    V = vis_enc.encode(images)

    if from_hub:
        preset = f"{vision_model}-{pooling.replace('+', '_')}"
        print(f"Loading pre-fitted adapter from Hub ({preset}, map_type={map_type}, mode=raw_cosine)...")
        q_enc = DinoTextQuery.from_hub(
            repo_id=hub_repo,
            preset=preset,
            map_type=map_type,  # type: ignore[arg-type]
            mode="raw_cosine",
        )
        T = q_enc.text_encoder.encode(captions)
        metrics = evaluate_retrieval(V, T, q_enc.rotation, search_space="dino_db")
        t2i = metrics["text_to_image"]
        print(
            f"\nZero-reindexing Hub eval ({n} images, raw_cosine mode): "
            f"T->I R@1={t2i['R@1']:.3f}  R@5={t2i['R@5']:.3f}  R@10={t2i['R@10']:.3f}"
        )
        db = l2_normalize(V)
        test_caps = captions
    else:
        n_test = max(100, n // 5)
        n_train = n - n_test
        txt_enc = PlatonicTextEncoder(text_model)
        print(f"Encoding {n} captions with {txt_enc.repo_id}...")
        T = txt_enc.encode(captions)

        V_train, T_train = V[:n_train], T[:n_train]
        V_test, T_test = V[n_train:], T[n_train:]
        test_caps = captions[n_train:]

        rot = fit_rotation(
            V_train,
            T_train,
            mode="raw_cosine",
            metadata={
                "vision_model": vis_enc.model_id,
                "pooling": pooling,
                "text_model": text_model,
                "fit_dataset": dataset_name,
            },
        )
        metrics = evaluate_retrieval(V_test, T_test, rot, search_space="dino_db")
        t2i = metrics["text_to_image"]
        print(
            f"\nHeld-out test ({n_test} pairs, raw_cosine mode): "
            f"T->I R@1={t2i['R@1']:.3f}  R@5={t2i['R@5']:.3f}  R@10={t2i['R@10']:.3f}"
        )

        if save_path:
            out = rot.save(save_path)
            print(f"Saved rotation matrix -> {out}")

        q_enc = DinoTextQuery(rotation=rot, text_encoder=txt_enc)
        db = l2_normalize(V_test)

    q_vec = q_enc.encode(query)
    scores = db @ q_vec
    top5 = np.argsort(-scores)[:5]

    print(f'\nTop-5 matches for query "{query}":')
    for rank, idx in enumerate(top5, start=1):
        print(f'  #{rank}  cos={scores[idx]:.3f}  "{test_caps[idx]}"')


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline synthetic or live DINO text-search demo.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--synthetic", action="store_true", help="Run fast offline NumPy demo (default)")
    group.add_argument("--live", action="store_true", help="Run live Hugging Face DINO demo")

    parser.add_argument("--vision-model", default="dinov2-vitb14")
    parser.add_argument("--pooling", default="cls", choices=["cls", "cls+mean_patch"])
    parser.add_argument("--text-model", default="all-mpnet-base-v2")
    parser.add_argument("--dataset", default="lmms-lab-encoder/flickr30k")
    parser.add_argument("--num-pairs", type=int, default=1500)
    parser.add_argument("--query", default="a dog running on the beach")
    parser.add_argument("--from-hub", action="store_true", help="Load pre-fitted InfoNCE adapter from HF Hub")
    parser.add_argument("--hub-repo", default=None, help="Optional HF Hub repo ID (defaults to DEFAULT_HUB_REPO)")
    parser.add_argument("--map-type", default="infonce_linear", choices=["infonce_linear", "infonce_mlp"])
    parser.add_argument("--save", default=None, help="Optional path to save fitted .safetensors rotation")
    args = parser.parse_args()

    if args.live:
        run_live_demo(
            vision_model=args.vision_model,
            pooling=args.pooling,
            text_model=args.text_model,
            dataset_name=args.dataset,
            num_pairs=args.num_pairs,
            query=args.query,
            from_hub=args.from_hub,
            hub_repo=args.hub_repo,
            map_type=args.map_type,
            save_path=args.save,
        )
    else:
        run_synthetic_demo()


if __name__ == "__main__":
    main()