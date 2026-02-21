"""
Task 3 — Build FAISS vector index from pre-computed embeddings.

Reads embeddings_{split}.npy files and constructs a FAISS IndexFlatIP
(inner product = cosine similarity, since embeddings are L2-normalised).

Saves:
  task3_retrieval/faiss_test.index   — index for the test split (primary)
  task3_retrieval/faiss_all.index    — index combining train+val+test

Usage:
    python task3_retrieval/build_index.py
    python task3_retrieval/build_index.py --splits test
"""

import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "task3_retrieval"


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build an exact nearest-neighbour index using inner product (= cosine
    similarity when vectors are L2-normalised).
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    return index


def save_index(index: faiss.IndexFlatIP, path: Path):
    faiss.write_index(index, str(path))
    print(f"  Saved index ({index.ntotal} vectors) → {path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--build_combined", action="store_true", default=True,
                   help="Also build a combined index over all splits")
    return p.parse_args()


def main():
    args = parse_args()

    # Build per-split indices
    all_embs_list, all_labels_list = [], []
    for split in args.splits:
        emb_path  = OUT_DIR / f"embeddings_{split}.npy"
        meta_path = OUT_DIR / f"metadata_{split}.json"

        if not emb_path.exists():
            print(f"  ⚠  Embeddings not found for split='{split}'. Run extract_embeddings.py first.")
            continue

        embs = np.load(emb_path).astype(np.float32)
        with open(meta_path) as f:
            meta = json.load(f)
        labels = np.array(meta["labels"])

        print(f"\nBuilding index for split='{split}'  ({len(embs)} vectors, dim={embs.shape[1]})")
        index = build_index(embs)
        save_index(index, OUT_DIR / f"faiss_{split}.index")

        all_embs_list.append(embs)
        all_labels_list.extend([{"split": split, "label": int(l)} for l in labels])

    # Combined index
    if args.build_combined and len(all_embs_list) > 1:
        combined = np.vstack(all_embs_list)
        print(f"\nBuilding combined index ({len(combined)} vectors)")
        idx_combined = build_index(combined)
        save_index(idx_combined, OUT_DIR / "faiss_all.index")

        with open(OUT_DIR / "metadata_all.json", "w") as f:
            json.dump({"items": all_labels_list}, f)
        print(f"  Metadata → {OUT_DIR / 'metadata_all.json'}")

    print("\nIndex construction complete.")


if __name__ == "__main__":
    main()
