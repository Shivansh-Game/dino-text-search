# dino-text-search

**Add text search to any existing DINOv2 or DINOv3 image vector database in 3 lines of Python—with zero re-indexing.**

Teams already index images with DINOv2 or DINOv3 because self-supervised vision features beat CLIP on fine-grained visual similarity, deduplication, and geometry. `dino-text-search` maps text queries from a frozen 109M `all-mpnet-base-v2` encoder directly into your untouched DINO vector space using tiny (2–12 MB) InfoNCE-trained `.safetensors` alignment maps—hitting **66.2% R@1 / 91.1% R@5 / 95.5% R@10** on Flickr30k 1k.

- **Zero DB migration:** `raw_cosine` adapters query standard L2-normalized DINO indexes directly—no re-encoding your image corpus.
- **Supports 384 Token Queries:** 5 times CLIP's 77 token limit.
- **Covers all 7 DINOv2 & DINOv3 backbones:** ViT-S/14, ViT-B/14, ViT-L/14, ViT-g/14, DINOv3-L/16, DINOv3-H+/16, and DINOv3-7B/16.
- **Pure-NumPy projection:** Pre-fitted `.safetensors` weights live on [Hugging Face Hub (`Shivansh-1127581/dino-text-rotations`)](https://huggingface.co/Shivansh-1127581/dino-text-rotations), not inside the pip package.
- **Custom domain tuning:** Fit your own adapter on your own catalog in seconds with `fit_adapter(...)`.

![dino-text-search live demo](assets/demo.gif)

---

## Install

```bash
pip install "dino-text-search[hf] @ git+https://github.com/Shivansh-Game/dino-text-search.git"
```

---

## Quickstart (3 Lines)

```python
from dino_text import DinoTextQuery

# Downloads the tiny .safetensors adapter from Hugging Face Hub automatically
enc = DinoTextQuery.from_hub(
    preset="dinov3-vitl16-cls",   # or any preset in the benchmark table below
    map_type="infonce_linear",    # "infonce_linear" (single matrix) or "infonce_mlp"
    mode="raw_cosine",            # zero changes to your existing cosine DINO index
)

q_vec = enc.encode("a golden retriever running on a beach")  # L2-normalized float32 vector
# Search your existing FAISS / Qdrant / Pinecone / pgvector DINO index with q_vec!
```

---

## Benchmarks (Flickr30k 1k Test, Text → Image)

All adapters are trained on **69,504 image–caption pairs** (Flickr30k train + COCO-Caption val) with frozen `all-mpnet-base-v2` and evaluated on the held-out **1,000-image Flickr30k test split** (1 query caption per image) against **untouched DINO image embeddings**.

### Headline Results (Best per Backbone)

| Backbone | Pooling | Mode | Map | Dim | R@1 | R@5 | R@10 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **DINOv3 ViT-7B/16** | `cls+mean_patch` | `centered` | `infonce_linear` | 8192→768 | **0.662** | 0.906 | 0.952 |
| **DINOv3 ViT-7B/16** | `cls+mean_patch` | `centered` | `infonce_mlp` | 8192→768 | 0.659 | **0.911** | **0.955** |
| **DINOv3 ViT-L/16** | `cls+mean_patch` | `centered` | `infonce_linear` | 2048→768 | **0.658** | **0.903** | **0.952** |
| **DINOv3 ViT-L/16** | `cls` | `centered` | `infonce_mlp` | 1024→768 | 0.633 | 0.876 | 0.942 |
| **DINOv3 ViT-H+/16** | `cls+mean_patch` | `centered` | `infonce_mlp` | 2560→768 | 0.628 | 0.885 | 0.950 |
| **DINOv2 ViT-L/14** | `cls+mean_patch` | `centered` | `infonce_mlp` | 2048→768 | 0.627 | 0.886 | 0.953 |
| **DINOv2 ViT-g/14** | `cls+mean_patch` | `centered` | `infonce_linear` | 3072→768 | 0.625 | 0.889 | 0.945 |
| **DINOv2 ViT-B/14** | `cls+mean_patch` | `centered` | `infonce_linear` | 1536→768 | 0.605 | 0.874 | 0.932 |
| **DINOv2 ViT-S/14** | `cls+mean_patch` | `centered` | `infonce_mlp` | 768→768 | 0.525 | 0.817 | 0.911 |

> **Key takeaways:**
> - **A single linear matrix (`infonce_linear`) matches the 2-layer MLP (`infonce_mlp`)** across most backbones—reaching **0.662 R@1 / 0.952 R@10** on DINOv3-7B and **0.658 R@1 / 0.952 R@10** on DINOv3-L/16.
> - **`raw_cosine` (zero DB changes) stays within 0.004–0.020 of `centered`** (e.g., `dinov3-vitl16-cls_mean_patch` hits **0.640 R@1 / 0.898 R@5 / 0.950 R@10** with zero re-indexing).
> - **DINOv3-L/16** (300M) delivers nearly identical retrieval accuracy to **DINOv3-7B/16** at a fraction of the compute and vector size.

<summary>Full 56-Adapter Benchmark Table (All Presets, Maps, and Modes) </summary>
<details>

| Preset | Map | Mode | Dim | m10NN | R@1 | R@5 | R@10 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `dinov2-vits14-cls` | `infonce_linear` | `raw_cosine` | 384→768 | 0.246 | 0.454 | 0.800 | 0.889 |
| `dinov2-vits14-cls` | `infonce_linear` | `centered` | 384→768 | 0.246 | 0.469 | 0.807 | 0.888 |
| `dinov2-vits14-cls` | `infonce_mlp` | `raw_cosine` | 384→768 | 0.246 | 0.468 | 0.797 | 0.895 |
| `dinov2-vits14-cls` | `infonce_mlp` | `centered` | 384→768 | 0.246 | 0.467 | 0.805 | 0.899 |
| `dinov2-vits14-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 768→768 | 0.242 | 0.515 | 0.823 | 0.906 |
| `dinov2-vits14-cls_mean_patch` | `infonce_linear` | `centered` | 768→768 | 0.242 | 0.512 | 0.819 | 0.904 |
| `dinov2-vits14-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 768→768 | 0.242 | 0.510 | 0.817 | 0.903 |
| `dinov2-vits14-cls_mean_patch` | `infonce_mlp` | `centered` | 768→768 | 0.242 | 0.525 | 0.817 | 0.911 |
| `dinov2-vitb14-cls` | `infonce_linear` | `raw_cosine` | 768→768 | 0.266 | 0.557 | 0.842 | 0.919 |
| `dinov2-vitb14-cls` | `infonce_linear` | `centered` | 768→768 | 0.266 | 0.561 | 0.844 | 0.919 |
| `dinov2-vitb14-cls` | `infonce_mlp` | `raw_cosine` | 768→768 | 0.266 | 0.566 | 0.847 | 0.925 |
| `dinov2-vitb14-cls` | `infonce_mlp` | `centered` | 768→768 | 0.266 | 0.563 | 0.845 | 0.929 |
| `dinov2-vitb14-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 1536→768 | 0.272 | 0.594 | 0.873 | 0.932 |
| `dinov2-vitb14-cls_mean_patch` | `infonce_linear` | `centered` | 1536→768 | 0.272 | 0.605 | 0.874 | 0.932 |
| `dinov2-vitb14-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 1536→768 | 0.272 | 0.598 | 0.871 | 0.930 |
| `dinov2-vitb14-cls_mean_patch` | `infonce_mlp` | `centered` | 1536→768 | 0.272 | 0.604 | 0.872 | 0.930 |
| `dinov2-vitl14-cls` | `infonce_linear` | `raw_cosine` | 1024→768 | 0.274 | 0.558 | 0.840 | 0.919 |
| `dinov2-vitl14-cls` | `infonce_linear` | `centered` | 1024→768 | 0.274 | 0.560 | 0.848 | 0.920 |
| `dinov2-vitl14-cls` | `infonce_mlp` | `raw_cosine` | 1024→768 | 0.274 | 0.564 | 0.843 | 0.930 |
| `dinov2-vitl14-cls` | `infonce_mlp` | `centered` | 1024→768 | 0.274 | 0.556 | 0.851 | 0.920 |
| `dinov2-vitl14-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 2048→768 | 0.281 | 0.623 | 0.887 | 0.944 |
| `dinov2-vitl14-cls_mean_patch` | `infonce_linear` | `centered` | 2048→768 | 0.281 | 0.623 | 0.883 | 0.944 |
| `dinov2-vitl14-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 2048→768 | 0.281 | 0.612 | 0.882 | 0.946 |
| `dinov2-vitl14-cls_mean_patch` | `infonce_mlp` | `centered` | 2048→768 | 0.281 | 0.627 | 0.886 | 0.953 |
| `dinov2-vitg14-cls` | `infonce_linear` | `raw_cosine` | 1536→768 | 0.276 | 0.579 | 0.848 | 0.920 |
| `dinov2-vitg14-cls` | `infonce_linear` | `centered` | 1536→768 | 0.276 | 0.576 | 0.854 | 0.923 |
| `dinov2-vitg14-cls` | `infonce_mlp` | `raw_cosine` | 1536→768 | 0.276 | 0.586 | 0.849 | 0.928 |
| `dinov2-vitg14-cls` | `infonce_mlp` | `centered` | 1536→768 | 0.276 | 0.583 | 0.858 | 0.927 |
| `dinov2-vitg14-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 3072→768 | 0.283 | 0.606 | 0.881 | 0.942 |
| `dinov2-vitg14-cls_mean_patch` | `infonce_linear` | `centered` | 3072→768 | 0.283 | 0.625 | 0.889 | 0.945 |
| `dinov2-vitg14-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 3072→768 | 0.283 | 0.606 | 0.888 | 0.944 |
| `dinov2-vitg14-cls_mean_patch` | `infonce_mlp` | `centered` | 3072→768 | 0.283 | 0.624 | 0.893 | 0.948 |
| `dinov3-vitl16-cls` | `infonce_linear` | `raw_cosine` | 1024→768 | 0.273 | 0.620 | 0.874 | 0.939 |
| `dinov3-vitl16-cls` | `infonce_linear` | `centered` | 1024→768 | 0.273 | 0.623 | 0.879 | 0.939 |
| `dinov3-vitl16-cls` | `infonce_mlp` | `raw_cosine` | 1024→768 | 0.273 | 0.626 | 0.875 | 0.945 |
| `dinov3-vitl16-cls` | `infonce_mlp` | `centered` | 1024→768 | 0.273 | 0.633 | 0.876 | 0.942 |
| `dinov3-vitl16-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 2048→768 | 0.276 | 0.640 | 0.898 | 0.950 |
| `dinov3-vitl16-cls_mean_patch` | `infonce_linear` | `centered` | 2048→768 | 0.276 | 0.658 | 0.903 | 0.952 |
| `dinov3-vitl16-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 2048→768 | 0.276 | 0.636 | 0.901 | 0.948 |
| `dinov3-vitl16-cls_mean_patch` | `infonce_mlp` | `centered` | 2048→768 | 0.276 | 0.656 | 0.902 | 0.951 |
| `dinov3-vith16plus-cls` | `infonce_linear` | `raw_cosine` | 1280→768 | 0.276 | 0.565 | 0.852 | 0.907 |
| `dinov3-vith16plus-cls` | `infonce_linear` | `centered` | 1280→768 | 0.276 | 0.568 | 0.847 | 0.912 |
| `dinov3-vith16plus-cls` | `infonce_mlp` | `raw_cosine` | 1280→768 | 0.276 | 0.588 | 0.855 | 0.920 |
| `dinov3-vith16plus-cls` | `infonce_mlp` | `centered` | 1280→768 | 0.276 | 0.592 | 0.854 | 0.918 |
| `dinov3-vith16plus-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 2560→768 | 0.272 | 0.595 | 0.878 | 0.941 |
| `dinov3-vith16plus-cls_mean_patch` | `infonce_linear` | `centered` | 2560→768 | 0.272 | 0.621 | 0.886 | 0.941 |
| `dinov3-vith16plus-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 2560→768 | 0.272 | 0.604 | 0.877 | 0.943 |
| `dinov3-vith16plus-cls_mean_patch` | `infonce_mlp` | `centered` | 2560→768 | 0.272 | 0.628 | 0.885 | 0.950 |
| `dinov3-vit7b16-cls` | `infonce_linear` | `raw_cosine` | 4096→768 | 0.276 | 0.622 | 0.876 | 0.936 |
| `dinov3-vit7b16-cls` | `infonce_linear` | `centered` | 4096→768 | 0.276 | 0.617 | 0.876 | 0.930 |
| `dinov3-vit7b16-cls` | `infonce_mlp` | `raw_cosine` | 4096→768 | 0.276 | 0.600 | 0.864 | 0.934 |
| `dinov3-vit7b16-cls` | `infonce_mlp` | `centered` | 4096→768 | 0.276 | 0.618 | 0.872 | 0.936 |
| `dinov3-vit7b16-cls_mean_patch` | `infonce_linear` | `raw_cosine` | 8192→768 | 0.279 | 0.635 | 0.898 | 0.947 |
| `dinov3-vit7b16-cls_mean_patch` | `infonce_linear` | `centered` | 8192→768 | 0.279 | 0.662 | 0.906 | 0.952 |
| `dinov3-vit7b16-cls_mean_patch` | `infonce_mlp` | `raw_cosine` | 8192→768 | 0.279 | 0.640 | 0.904 | 0.951 |
| `dinov3-vit7b16-cls_mean_patch` | `infonce_mlp` | `centered` | 8192→768 | 0.279 | 0.659 | 0.911 | 0.955 |
</details>
---

## Fit Your Own Custom Domain Adapter

Need text search on a specialized catalog (e-commerce, medical scans, satellite imagery, anime, robotics)? Fit your own adapter directly on your existing DINO vectors or raw images:

```python
from dino_text import DinoTextQuery, fit_adapter

# Option A: Already have DINO vectors in your DB (shape: (N, d_img)) — zero image re-encoding
adapter = fit_adapter(
    captions=["red running shoe", "blue denim jacket", ...],  # or [["cap1", "cap2"], ...]
    image_embeddings=my_dino_vectors,
    method="infonce_linear",       # "infonce_linear" | "infonce_mlp" | "ridge" | "orthogonal"
    mode="raw_cosine",             # "raw_cosine" (zero DB changes) or "centered"
    save_path="my_domain_adapter.safetensors",
)

# Option B: Start from raw PIL images or file paths
# adapter = fit_adapter(captions=..., images=my_image_paths, vision_model="dinov3-vitl16")

enc = DinoTextQuery.from_file("my_domain_adapter.safetensors")
q_vec = enc.encode("white leather sneakers")
```

**Expected data format:**
- `image_embeddings`: 2D NumPy array of shape `(N, d_img)` (or `images`: list of `N` PIL images / file paths).
- `captions`: `list[str]` of length `N` (1 caption per image) or `list[list[str]]` of length `N` (multiple captions per image, sampled randomly per epoch during InfoNCE training).
- For small datasets (`N < 32`) or CPU-only fitting, use `method="ridge"` (pure NumPy, finishes in under a second).

---

## How It Works

1. **Frozen backbones:** Both the DINOv2/DINOv3 image embeddings and the 109M `all-mpnet-base-v2` text encoder stay 100% frozen.
2. **Per-block balancing (`cls+mean_patch`):** `[CLS]` and mean-patch tokens are each unit-L2-normalized before concatenation so neither block dominates the dot product.
3. **InfoNCE alignment:** A single linear matrix $W$ (`infonce_linear`) or residual 2-layer GELU MLP (`infonce_mlp`), warm-started from closed-form $T \to V$ Ridge regression, is trained with symmetric InfoNCE contrastive loss against your frozen DINO embeddings. At query time, projection runs in pure NumPy.

---

## Limitations

- The pre-fitted Hub packs are trained on ~69.5k natural photographs (Flickr30k + COCO), so they perform best on everyday scenes, objects, people, and general product photography.
- They will not match CLIP on OCR / text-in-images, stylized art, or niche scientific domains out of the box—use `fit_adapter(...)` on a few thousand domain-specific image–caption pairs to adapt cleanly.

---

## License & Credits

MIT License. Inspired by the Platonic Representation Hypothesis (*Proving and Improving the Platonic Representation Hypothesis with JEPAs*, Balestriero & LeCun, 2026) and built on Meta's DINOv2 / DINOv3 and `sentence-transformers/all-mpnet-base-v2`.
