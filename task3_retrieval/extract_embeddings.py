"""
Task 3 — Embedding extraction using BiomedCLIP.

Uses microsoft/BiomedCLIP-PubMed128-xmlrob-large-vit-b-16 via open_clip.
Falls back to openai/clip-vit-base-patch32 if BiomedCLIP is unavailable.

Extracts embeddings for ALL splits and saves:
  - task3_retrieval/embeddings_{split}.npy  : float32 arrays (N, D)
  - task3_retrieval/metadata_{split}.json   : index → {label, split}
  - task3_retrieval/model_info.json         : which model was used

Usage:
    python task3_retrieval/extract_embeddings.py
    python task3_retrieval/extract_embeddings.py --split test --batch_size 128
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "task3_retrieval"
OUT_DIR.mkdir(exist_ok=True)

# ─── Model loading ────────────────────────────────────────────────────────────

def load_biomedclip():
    """Load BiomedCLIP via open_clip."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMed128-xmlrob-large-vit-b-16"
    )
    tokenizer = open_clip.get_tokenizer(
        "hf-hub:microsoft/BiomedCLIP-PubMed128-xmlrob-large-vit-b-16"
    )
    return model, preprocess, tokenizer, "biomedclip"


def load_openclip():
    """Fallback: standard OpenAI CLIP ViT-B/32."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer, "clip-vit-b-32"


def load_model():
    try:
        print("  Attempting to load BiomedCLIP …")
        return load_biomedclip()
    except Exception as e:
        print(f"  BiomedCLIP unavailable ({e}). Falling back to CLIP ViT-B/32.")
        return load_openclip()


# ─── Extraction ───────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model, preprocess, dataset_raw, batch_size: int, device):
    """
    dataset_raw: list of (PIL_image, label_int) tuples
    Returns: (embeddings np.float32 [N, D], labels np.int [N])
    """
    model.eval()
    all_embs, all_labels = [], []
    imgs_batch, labels_batch = [], []

    def flush():
        if not imgs_batch:
            return
        tensors = torch.stack([preprocess(img) for img in imgs_batch]).to(device)
        embs = model.encode_image(tensors)
        # L2-normalise for cosine similarity
        embs = embs / embs.norm(dim=-1, keepdim=True)
        all_embs.append(embs.cpu().float().numpy())
        all_labels.extend(labels_batch)
        imgs_batch.clear()
        labels_batch.clear()

    for pil_img, label in tqdm(dataset_raw, desc="  extracting", leave=False):
        imgs_batch.append(pil_img.convert("RGB"))
        labels_batch.append(label)
        if len(imgs_batch) >= batch_size:
            flush()
    flush()

    return np.vstack(all_embs), np.array(all_labels, dtype=np.int32)


@torch.no_grad()
def encode_text(model, tokenizer, texts: list, device):
    """Encode a list of text strings into L2-normalised embeddings."""
    tokens = tokenizer(texts).to(device)
    embs = model.encode_text(tokens)
    embs = embs / embs.norm(dim=-1, keepdim=True)
    return embs.cpu().float().numpy()


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--batch_size", type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, preprocess, tokenizer, model_name = load_model()
    model = model.to(device)
    print(f"  Model: {model_name}")

    import medmnist
    from medmnist import PneumoniaMNIST

    for split in args.splits:
        print(f"\nProcessing split: {split}")
        ds = PneumoniaMNIST(split=split, download=True, as_rgb=False)
        raw = [(img, int(lbl[0])) for img, lbl in ds]

        embs, labels = extract_embeddings(model, preprocess, raw, args.batch_size, device)

        out_emb  = OUT_DIR / f"embeddings_{split}.npy"
        out_meta = OUT_DIR / f"metadata_{split}.json"
        np.save(out_emb, embs)
        with open(out_meta, "w") as f:
            json.dump({"split": split, "labels": labels.tolist(), "model": model_name}, f)

        print(f"  Embeddings: {embs.shape}  → {out_emb}")
        print(f"  Metadata   → {out_meta}")

    # Save model info for downstream use
    with open(OUT_DIR / "model_info.json", "w") as f:
        json.dump({"model_name": model_name}, f)

    # Optionally validate text encoding
    sample_texts = ["normal chest X-ray", "pneumonia with bilateral infiltrates"]
    text_embs = encode_text(model, tokenizer, sample_texts, device)
    print(f"\nText encoding test: {text_embs.shape}  ✓")
    print("Embedding extraction complete.")


if __name__ == "__main__":
    main()
