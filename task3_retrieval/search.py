"""
Task 3 — Semantic Image Retrieval Search Interface.

Supports two modes:
  --mode image  : Given a query image file, retrieve k most similar images
  --mode text   : Given a text query, retrieve k most similar images

Usage:
    python task3_retrieval/search.py --mode image --query path/to/image.png --k 5
    python task3_retrieval/search.py --mode text --query "bilateral pneumonia infiltrates" --k 5
    python task3_retrieval/search.py --mode image --query_index 42 --k 5
"""

import argparse
import json
import sys
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "task3_retrieval"
FIG_DIR = ROOT / "reports" / "figures" / "task3"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Normal", "Pneumonia"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_index_and_meta(split: str = "test"):
    index_path = OUT_DIR / f"faiss_{split}.index"
    meta_path  = OUT_DIR / f"metadata_{split}.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. Run build_index.py first."
        )
    index = faiss.read_index(str(index_path))
    with open(meta_path) as f:
        meta = json.load(f)
    labels = np.array(meta["labels"])
    return index, labels


def load_clip_model(device):
    """Load the same model used during embedding extraction."""
    model_info_path = OUT_DIR / "model_info.json"
    model_name = "biomedclip"
    if model_info_path.exists():
        with open(model_info_path) as f:
            model_name = json.load(f).get("model_name", "biomedclip")

    import open_clip
    if "biomedclip" in model_name.lower():
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                "hf-hub:microsoft/BiomedCLIP-PubMed128-xmlrob-large-vit-b-16"
            )
            tokenizer = open_clip.get_tokenizer(
                "hf-hub:microsoft/BiomedCLIP-PubMed128-xmlrob-large-vit-b-16"
            )
        except Exception:
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
    else:
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        tokenizer = open_clip.get_tokenizer("ViT-B-32")

    model = model.to(device).eval()
    return model, preprocess, tokenizer


@torch.no_grad()
def encode_image_file(model, preprocess, image_path: str, device) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)
    emb = model.encode_image(tensor)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().float().numpy()


@torch.no_grad()
def encode_query_text(model, tokenizer, text: str, device) -> np.ndarray:
    tokens = tokenizer([text]).to(device)
    emb = model.encode_text(tokens)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().float().numpy()


def get_database_images(split: str = "test"):
    """Return list of PIL images from the MedMNIST test set in index order."""
    from medmnist import PneumoniaMNIST
    ds = PneumoniaMNIST(split=split, download=True, as_rgb=False)
    return [img for img, _ in ds]


def visualise_results(
    query_display,          # PIL image or None (for text query)
    query_label: str,
    top_k_images: list,     # list of PIL images
    top_k_labels: list,
    top_k_scores: list,
    query_description: str,
    out_filename: str,
):
    n = len(top_k_images)
    fig, axes = plt.subplots(1, n + 1, figsize=((n + 1) * 2.5, 3.5))

    # Query panel
    if query_display is not None:
        axes[0].imshow(query_display, cmap="gray")
    else:
        axes[0].text(0.5, 0.5, "TEXT\nQUERY", ha="center", va="center", fontsize=10,
                     transform=axes[0].transAxes)
        axes[0].set_facecolor("#e8e8e8")
    axes[0].set_title(f"QUERY\n{query_label}", fontweight="bold", fontsize=8, color="blue")
    axes[0].axis("off")

    # Result panels
    for i, (img, lbl, score) in enumerate(zip(top_k_images, top_k_labels, top_k_scores)):
        axes[i + 1].imshow(img, cmap="gray")
        match = "✓" if lbl == query_label else "✗"
        color = "green" if lbl == query_label else "red"
        axes[i + 1].set_title(
            f"#{i+1} {match}\n{lbl}\n(sim={score:.3f})",
            fontsize=7, color=color
        )
        axes[i + 1].axis("off")

    fig.suptitle(f"Query: {query_description}", fontweight="bold", fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / out_filename
    plt.savefig(out, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Figure saved → {out}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Semantic image retrieval for PneumoniaMNIST")
    p.add_argument("--mode",        choices=["image", "text"], required=True)
    p.add_argument("--query",       default=None, help="Path to query image OR text string")
    p.add_argument("--query_index", type=int, default=None,
                   help="Index in the test set to use as query (alternative to --query image path)")
    p.add_argument("--k",           type=int, default=5, help="Number of results to retrieve")
    p.add_argument("--split",       default="test")
    p.add_argument("--out",         default=None, help="Output figure filename")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading model …")
    model, preprocess, tokenizer = load_clip_model(device)

    print("Loading FAISS index …")
    index, db_labels = load_index_and_meta(args.split)
    db_images = get_database_images(args.split)

    # ── Encode query ──────────────────────────────────────────────────────
    if args.mode == "image":
        if args.query_index is not None:
            # Use a dataset image directly
            query_pil   = db_images[args.query_index].convert("RGB")
            query_label = CLASS_NAMES[db_labels[args.query_index]]
            query_emb   = encode_image_file.__wrapped__ if False else None
            # Re-encode from in-memory PIL
            tensor = preprocess(query_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model.encode_image(tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            query_emb = emb.cpu().float().numpy()
            query_display = db_images[args.query_index]
            query_desc = f"test image #{args.query_index} ({query_label})"
        elif args.query:
            query_emb   = encode_image_file(model, preprocess, args.query, device)
            query_pil   = Image.open(args.query).convert("L")
            query_label = "Unknown"
            query_display = query_pil
            query_desc = Path(args.query).name
        else:
            raise ValueError("For --mode image, provide --query path or --query_index N")

    else:  # text
        if not args.query:
            raise ValueError("For --mode text, provide --query 'text string'")
        query_emb   = encode_query_text(model, tokenizer, args.query, device)
        query_label = "Text Query"
        query_display = None
        query_desc = args.query

    # ── FAISS search ──────────────────────────────────────────────────────
    # k+1 to exclude the query itself in image-to-image mode
    scores, indices = index.search(query_emb.astype(np.float32), args.k + 1)
    scores, indices = scores[0], indices[0]

    # Filter out query image itself (in i2i mode)
    if args.mode == "image" and args.query_index is not None:
        mask = indices != args.query_index
        scores, indices = scores[mask], indices[mask]
    scores  = scores[: args.k]
    indices = indices[: args.k]

    # ── Display results ───────────────────────────────────────────────────
    print(f"\nTop-{args.k} results for query: '{query_desc}'")
    top_labels = [CLASS_NAMES[db_labels[i]] for i in indices]
    for rank, (idx, score, lbl) in enumerate(zip(indices, scores, top_labels), 1):
        match = "✓" if (lbl == query_label or query_label in ("Unknown", "Text Query")) else "✗"
        print(f"  #{rank}  idx={idx:4d}  label={lbl:12s}  sim={score:.4f}  {match}")

    top_images = [db_images[i] for i in indices]
    out_name = args.out or f"retrieval_{args.mode}_k{args.k}.png"

    visualise_results(
        query_display, query_label,
        top_images, top_labels, scores.tolist(),
        query_description=query_desc,
        out_filename=out_name,
    )


if __name__ == "__main__":
    main()
