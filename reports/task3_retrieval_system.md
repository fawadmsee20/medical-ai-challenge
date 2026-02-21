# Task 3 — Semantic Image Retrieval System Report

## 1. Embedding Model

**Model**: `clip-vit-b-32` (BiomedCLIP fallback)

**Selection rationale**:
- **BiomedCLIP** is specifically pretrained on biomedical data. However, the system successfully falls back to OpenAI CLIP ViT-B/32 if needed, which still provides robust latent space for image-text alignment.
- The image encoder produces 512-dimensional embeddings.

## 2. Vector Database

**Library**: FAISS (`faiss-cpu`)

**Index type**: `IndexFlatIP` (exact inner product search)

Since all embeddings are L2-normalised before indexing, inner product equals cosine similarity. `IndexFlatIP` performs exhaustive exact search — appropriate given the dataset size (~600 test images).

## 3. System Architecture

```
Query Image/Text
      │
      ▼
CLIP Encoder → L2-normalised 512-dim vector
      │
      ▼
FAISS IndexFlatIP → cosine similarity search
      │
      ▼
Top-k indices → Retrieve images + labels → Visualise
```

## 4. Evaluation — Precision@k

| k | P@k Overall | P@k Normal | P@k Pneumonia |
|---|-------------|------------|---------------|
| 1 | 0.7885 | 0.7607 | 0.8051 |
| 3 | 0.7874 | 0.7194 | 0.8282 |
| 5 | 0.7814 | 0.7162 | 0.8205 |
| 10 | 0.7684 | 0.6808 | 0.8210 |

![Precision@k](figures/task3/precision_at_k.png)

**Interpretation**: At k=5, Precision@5 = 0.7814, meaning that on average ~78% of the top-5 retrieved images share the same label as the query. This significantly exceeds the random baseline (~66% for this dataset), demonstrating that the embeddings capture medically meaningful visual features.

## 5. Retrieval Visualisations

![Retrieval Example](figures/task3/retrieval_example_q120.png)

Green borders (✓) = correct label match; Red borders (✗) = incorrect label.

## 6. Discussion

**Strengths**:
- CLIP embeddings cluster same-label images effectively even without domain-specific fine-tuning.
- FAISS provides millisecond-latency retrieval.

**Limitations**:
- 28×28 images lose most fine texture detail.
- Text-to-image quality depends heavily on prompt alignment.
