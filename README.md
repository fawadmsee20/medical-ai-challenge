# Medical AI Challenge

> **GitHub Repository**: [https://github.com/fawadmsee20/medical-ai-challenge](https://github.com/fawadmsee20/medical-ai-challenge)  
> **Colab Notebook**: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fawadmsee20/medical-ai-challenge/blob/main/notebooks/medical_ai_challenge.ipynb)

A complete prototype system integrating CNN classification, VLM report generation, and semantic image retrieval on the PneumoniaMNIST dataset.

## Repository Structure

```
d:\Alfaisal\
├── data/                          # Data loading utilities
├── models/                        # Saved model weights
├── task1_classification/          # CNN classifier + evaluation
│   ├── train.py
│   └── evaluate.py
├── task2_report_generation/       # VLM report generation
│   └── generate_report.py
├── task3_retrieval/               # Semantic retrieval system
│   ├── extract_embeddings.py
│   ├── build_index.py
│   ├── search.py
│   └── evaluate_retrieval.py
├── notebooks/                     # Google Colab notebook
│   └── medical_ai_challenge.ipynb
├── reports/                       # Markdown reports + figures
│   ├── figures/task1/
│   ├── figures/task2/
│   ├── figures/task3/
│   ├── task1_classification_report.md
│   ├── task2_report_generation.md
│   └── task3_retrieval_system.md
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) For Task 2 MedGemma access — set HuggingFace token
set HF_TOKEN=your_token_here
```

## Task 1 — CNN Classification

```bash
# Train (uses EfficientNet-B0, ~20 epochs)
python task1_classification/train.py --epochs 20 --batch_size 64

# Evaluate and generate all figures
python task1_classification/evaluate.py --weights models/task1_efficientnet.pth
```

Outputs saved to `reports/figures/task1/` and `reports/task1_classification_report.md`.

## Task 2 — VLM Report Generation

```bash
# Using BLIP-2 (no token required, lighter model)
python task2_report_generation/generate_report.py --model blip2 --num_samples 10

# Using MedGemma (requires HF_TOKEN with approved access)
python task2_report_generation/generate_report.py --model medgemma --num_samples 10
```

Outputs saved to `reports/task2_generated_reports.json` and `reports/task2_report_generation.md`.

## Task 3 — Semantic Retrieval

```bash
# 1. Extract embeddings (BiomedCLIP)
python task3_retrieval/extract_embeddings.py

# 2. Build FAISS index
python task3_retrieval/build_index.py

# 3. Evaluate Precision@k
python task3_retrieval/evaluate_retrieval.py

# 4. Search: image-to-image
python task3_retrieval/search.py --mode image --query reports/figures/task1/failure_case_0.png --k 5

# 5. Search: text-to-image
python task3_retrieval/search.py --mode text --query "bilateral infiltrates consistent with pneumonia" --k 5
```

## Google Colab

Open `notebooks/medical_ai_challenge.ipynb` in Google Colab. All three tasks run end-to-end.  
Designed for Colab free tier (GPU optional but recommended for Tasks 2 & 3).

## Requirements

- Python 3.9+
- Tasks 1 & 3: CPU-compatible (GPU optional)
- Task 2: GPU strongly recommended (≥8 GB VRAM), or use Colab T4.
- MedGemma: Requires HuggingFace account + model approval at https://huggingface.co/google/medgemma-4b-it

## Model Weights

Task 1 weights are saved to `models/task1_efficientnet.pth` after training.  
Task 2 & 3 models are downloaded automatically from HuggingFace Hub on first run.
