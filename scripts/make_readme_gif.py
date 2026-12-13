#!/usr/bin/env python3
"""Generate an animated live-search GIF (`assets/demo.gif`) for your GitHub README.

Renders a sleek search-bar UI that types each query character-by-character and
retrieves the real Top-5 images from the held-out Flickr30k test split (last 1,000
images, zero training overlap) using your untouched DINO index + published Hub pack.

Example (PowerShell):
    python scripts/make_readme_gif.py --model dinov3-vitl16 --pooling cls+mean_patch --out assets/demo.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_QUERIES = [
    "a dog running on a sandy beach",
    "a musician playing guitar on stage",
    "a cyclist riding down a city street",
    "children playing soccer on a grassy field",
]


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if mono:
        candidates = [
            "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
    elif bold:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rounded_thumb(img: Image.Image, size: int = 164, radius: int = 12) -> Image.Image:
    sq = ImageOps.fit(img.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(sq, (0, 0), mask)
    return out


def render_frame(
    *,
    header_tag: str,
    typed_text: str,
    show_cursor: bool,
    status_text: str,
    thumbs: list[Image.Image] | None,
    scores: list[float] | None,
    reveal_count: int = 5,
    width: int = 960,
    height: int = 396,
) -> Image.Image:
    bg = (15, 18, 24)
    card_bg = (24, 29, 39)
    border = (48, 56, 72)
    accent = (77, 159, 255)
    text_main = (241, 245, 249)
    text_muted = (148, 163, 184)

    img = Image.new("RGBA", (width, height), bg + (255,))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(18, bold=True)
    f_badge = _load_font(13, mono=True)
    f_query = _load_font(20, bold=False)
    f_status = _load_font(13, mono=True)
    f_score = _load_font(13, mono=True)

    # Top header bar (dynamically sized badge pill so text never overflows)
    draw.text((28, 31), "dino-text-search", font=f_title, fill=text_main, anchor="lm")
    title_box = draw.textbbox((28, 31), "dino-text-search", font=f_title, anchor="lm")
    badge_x = title_box[2] + 18
    tb = draw.textbbox((0, 0), header_tag, font=f_badge)
    badge_w = (tb[2] - tb[0]) + 28
    draw.rounded_rectangle((badge_x, 18, badge_x + badge_w, 44), radius=13, fill=card_bg, outline=border, width=1)
    draw.text((badge_x + badge_w / 2, 31), header_tag, font=f_badge, fill=accent, anchor="mm")

    # Search input bar
    bar_box = (28, 60, width - 28, 114)
    draw.rounded_rectangle(bar_box, radius=14, fill=card_bg, outline=accent if typed_text else border, width=2)
    draw.ellipse((46, 79, 62, 95), outline=text_muted, width=2)
    draw.line((60, 93, 67, 100), fill=text_muted, width=2)

    cursor = "|" if show_cursor else ""
    draw.text((80, 87), f"{typed_text}{cursor}", font=f_query, fill=text_main, anchor="lm")

    # Status line
    draw.text((32, 134), status_text, font=f_status, fill=text_muted, anchor="lm")

    # Result cards row (5 evenly spaced cards with clean inner padding)
    card_w = 168
    pad = 6
    thumb_sz = card_w - 2 * pad  # 156px
    gap = 16
    total_w = 5 * card_w + 4 * gap  # 904px -> exact 28px margins on both sides
    start_x = (width - total_w) // 2
    top_y = 156
    card_h = pad + thumb_sz + 36

    for i in range(5):
        cx = start_x + i * (card_w + gap)
        draw.rounded_rectangle(
            (cx, top_y, cx + card_w, top_y + card_h),
            radius=14,
            fill=card_bg,
            outline=border,
            width=1,
        )
        if thumbs is not None and scores is not None and i < reveal_count:
            tx, ty = cx + pad, top_y + pad
            thumb_fit = thumbs[i] if thumbs[i].size == (thumb_sz, thumb_sz) else _rounded_thumb(thumbs[i], size=thumb_sz, radius=10)
            img.alpha_composite(thumb_fit, (tx, ty))
            # Centered rank pill overlay
            draw.rounded_rectangle((tx + 8, ty + 8, tx + 38, ty + 30), radius=8, fill=(15, 18, 24, 220))
            draw.text((tx + 23, ty + 19), f"#{i + 1}", font=f_score, fill=accent, anchor="mm")
            # Centered cosine score in card footer
            footer_cy = top_y + pad + thumb_sz + 18
            draw.text((cx + card_w / 2, footer_cy), f"cos = {scores[i]:.3f}", font=f_score, fill=text_main, anchor="mm")

    return img.convert("RGB")

def build_gif(
    results: list[tuple[str, list[Image.Image], list[float]]],
    header_tag: str,
    out_path: Path,
) -> None:
    frames: list[Image.Image] = []
    durations: list[int] = []

    for query, raw_imgs, scores in results:
        thumbs = [_rounded_thumb(im, size=156, radius=10) for im in raw_imgs]

        # 1. Typing animation (2 chars per frame for crisp, snappy pace)
        for k in range(2, len(query) + 1, 2):
            frames.append(
                render_frame(
                    header_tag=header_tag,
                    typed_text=query[:k],
                    show_cursor=True,
                    status_text="Typing query...",
                    thumbs=None,
                    scores=None,
                )
            )
            durations.append(55)

        # Ensure full query frame appears
        frames.append(
            render_frame(
                header_tag=header_tag,
                typed_text=query,
                show_cursor=True,
                status_text="Projecting text -> untouched DINO vector DB (pure NumPy)...",
                thumbs=None,
                scores=None,
            )
        )
        durations.append(260)

        # 2. Staggered reveal of Top-5 results
        for rev in range(1, 6):
            frames.append(
                render_frame(
                    header_tag=header_tag,
                    typed_text=query,
                    show_cursor=False,
                    status_text="Top-5 cosine matches  •  zero DB re-indexing  •  held-out Flickr30k (1,000 imgs)",
                    thumbs=thumbs,
                    scores=scores,
                    reveal_count=rev,
                )
            )
            durations.append(85 if rev < 5 else 2400)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Quantize with adaptive palette for clean gradients & small GitHub-friendly file size
    pal_frames = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an animated README search GIF for dino-text-search.")
    parser.add_argument("--model", default="dinov2-vitb14", help="DINO preset (e.g. dinov2-vitb14, dinov3-vitl16)")
    parser.add_argument("--pooling", default="cls+mean_patch", choices=["cls", "cls+mean_patch"])
    parser.add_argument("--map-type", default="infonce_linear", choices=["infonce_linear", "infonce_mlp"])
    parser.add_argument("--mode", default="raw_cosine", choices=["raw_cosine", "centered"])
    parser.add_argument("--num-images", type=int, default=1000, help="Held-out Flickr30k test images to index")
    parser.add_argument("--out", default="assets/demo.gif", help="Output GIF path")
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES, help="Queries to animate")
    args = parser.parse_args()

    from datasets import load_dataset
    from dino_text import DinoTextQuery
    from dino_text.encoders import DinoVisionEncoder
    from dino_text.procrustes import l2_normalize

    print(f"Loading {args.num_images} held-out Flickr30k test images...")
    ds = load_dataset("lmms-lab-encoder/flickr30k", split=f"test[-{args.num_images}:]")
    images = [ds[i]["image"] for i in range(len(ds))]

    vis_enc = DinoVisionEncoder(args.model, pooling=args.pooling)  # type: ignore[arg-type]
    print(f"Encoding {len(images)} images with {vis_enc.model_id} ({args.pooling}) on device={vis_enc.device}...")
    chunks = []
    bs = 64 if vis_enc.device == "cuda" else 16
    for i in range(0, len(images), bs):
        chunks.append(vis_enc.encode(images[i : i + bs], batch_size=bs))
        print(f"  encoded {min(i + bs, len(images))}/{len(images)}", end="\r", flush=True)
    print()
    V = np.concatenate(chunks, axis=0)

    preset = f"{args.model}-{args.pooling.replace('+', '_')}"
    print(f"Loading Hub adapter: {preset}_{args.map_type}_{args.mode}.safetensors ...")
    q_enc = DinoTextQuery.from_hub(preset=preset, map_type=args.map_type, mode=args.mode)  # type: ignore[arg-type]
    db = q_enc.prepare_db_images(V) if args.mode == "centered" else l2_normalize(V)

    results = []
    for query in args.queries:
        q_vec = q_enc.encode(query)
        scores = db @ q_vec
        top5 = np.argsort(-scores)[:5]
        results.append((query, [images[int(idx)] for idx in top5], [float(scores[int(idx)]) for idx in top5]))

    out_path = Path(args.out)
    header_tag = f"{preset}  •  {args.map_type}  •  {args.mode}"
    print(f"Rendering animated GIF ({len(results)} queries) -> {out_path} ...")
    build_gif(results, header_tag=header_tag, out_path=out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done! Saved {out_path} ({size_mb:.2f} MB)")
    print(f'Add to README.md:\n![dino-text-search live demo]({args.out.replace(chr(92), "/")})')


if __name__ == "__main__":
    main()