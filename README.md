# dino-text-search

Add text search to any existing **DINOv2** or **DINOv3** image vector database—without re-indexing your images or running a second vision encoder like CLIP.

Based on Balestriero & LeCun (*Proving and Improving the Platonic Representation Hypothesis with JEPAs*, [arXiv:2610.39302](https://arxiv.org/abs/2610.39302), and *Platonic Reasoning*, [arXiv:2611.41696](https://arxiv.org/abs/2611.41696)): a tiny 109M-parameter good-view text JEPA aligns with frozen DINOv2/DINOv3 vision encoders up to a **single orthogonal rotation matrix** (a few megabytes, fitted via one SVD in under 2 seconds).

## Why Use This?

- **Zero re-indexing:** Keep your existing FAISS, Qdrant, Milvus, Pinecone, or pgvector DINO index untouched using `mode="raw_cosine"`.
- **Tiny query footprint:** Runs a 109M BERT-B text encoder + one matrix multiply (~10–20 ms on CPU).
- **Hot-swappable vision encoders:** Moving from DINOv2 to DINOv3 only requires swapping a 2–6 MB `.safetensors` rotation file.

## Installation

```bash
# Core math + offline toy demo (pure NumPy)
pip install -e .

# Full Hugging Face support (DINOv2/DINOv3 + Platonic JEPA + safetensors)
pip install -e ".[hf]"

# Optional: dataset loaders for batch-fitting the full DINO rotation pack
pip install -e ".[hf,datasets]"
```

## Quickstart (3 Lines)

```python
from dino_text import DinoTextQuery

# Load a pre-fitted rotation (from Hugging Face Hub or a local .safetensors file)
encoder = DinoTextQuery.from_file("rotations/dinov2-vitb14-cls_raw_cosine.safetensors")
query_vec = encoder.encode("a golden retriever running on the beach")  # shape (768,), L2-normalized

# Search your existing DINOv2 vector DB directly with cosine similarity!
```

## Try the Toy Demo Right Now

Run the **offline synthetic demo** (pure NumPy, no downloads, runs in ~1 second):

```bash
python examples/toy_demo.py --synthetic
```

Run the **live Hugging Face demo** (`facebook/dinov2-base` + `galilai-group/platonic-captioner-photo` `text_jepa/` on Flickr30k):

```bash
python examples/toy_demo.py --live --num-pairs 1500 --query "a dog running on the beach" --save demo_rot.safetensors
```

## Fitting & Publishing Your Own DINO Rotation Pack

### Batch-fit the full DINOv2 / DINOv3 matrix pack

```bash
python scripts/fit_all_dino_pack.py \
    --dataset nlphuji/flickr30k \
    --models dinov2-vits14 dinov2-vitb14 dinov2-vitl14 dinov2-vitg14 \
    --poolings cls cls+mean_patch \
    --out-dir rotations/ \
    --push-to-hub your-username/dino-text-rotations
```

This generates both `centered` (highest accuracy) and `raw_cosine` (zero-migration drop-in for raw L2-normalized DINO indexes) `.safetensors` files and prints a ready-to-paste Markdown benchmark table.

### Fit a custom domain rotation from precomputed `.npy` embeddings

```bash
dino-text-fit \
    --vision my_dino_embeddings.npy \
    --text my_jepa_embeddings.npy \
    --mode raw_cosine \
    --out custom_domain.safetensors
```

## `centered` vs. `raw_cosine` Mode

| Mode | When to use | Image DB requirement |
| :--- | :--- | :--- |
| `raw_cosine` | You already have raw L2-normalized DINO vectors in production and cannot re-index. | None (drop-in). |
| `centered` | You are building a new index or can subtract `mu_v` before normalizing. | Subtract `rot.mu_v`, then L2-normalize. |

## Known Limitations

- Designed for **scene, object, and conceptual search** (what is in the photo). Not intended for OCR or fine-grained text-in-image queries.
- Text queries are truncated to 64 tokens to match the Platonic JEPA training setup.

## Upstream Models & Licenses

- This repository's code and any fitted rotation matrices you publish: **MIT License**.
- Platonic JEPA text encoders: [`galilai-group/platonic-captioner-photo`](https://huggingface.co/galilai-group/platonic-captioner-photo) (`text_jepa/`) and [`galilai-group/platonic-jepa-wiki-bert-l`](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l).
- Vision backbones: Meta's DINOv2 (`facebook/dinov2-*`) and DINOv3 (`facebook/dinov3-*`, gated on Hugging Face). Users download upstream weights under their respective licenses.
