#!/usr/bin/env python3
"""
Classify a customer support tweet into one of seven categories.

Usage:
    python predict.py "I've been overcharged on my last bill"
    python predict.py --distilbert "Your app keeps crashing"
    python predict.py --top-3 "Where is my package?"

The baseline (TF-IDF + Logistic Regression, 1.9 MB) is the default. It runs
CPU-only in milliseconds. Pass --distilbert to use the fine-tuned transformer
instead; it downloads from Hugging Face Hub on first use (~270 MB, cached
afterwards).
"""

import argparse
import pickle
import sys
from pathlib import Path


MODELS_DIR = Path(__file__).parent / "models"
HF_REPO = "Vishesh062/customer-support-tweet-classifier"


def predict_baseline(texts, top_k=1):
    """Returns a list of (category, confidence) tuples per text.

    If top_k > 1, returns a list of lists with the top-K predictions sorted
    by confidence.
    """
    with open(MODELS_DIR / "baseline.pkl", "rb") as f:
        model = pickle.load(f)

    proba = model.predict_proba(texts)
    classes = model.classes_

    results = []
    for row in proba:
        ranked = sorted(zip(classes, row), key=lambda x: -x[1])[:top_k]
        results.append(ranked if top_k > 1 else ranked[0])
    return results


def predict_distilbert(texts, top_k=1):
    """Same shape of return as predict_baseline.

    Loads the model from models/distilbert/ if present locally; otherwise
    downloads from Hugging Face Hub (Vishesh062/customer-support-tweet-classifier)
    and caches it under ~/.cache/huggingface/ for future runs.
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError:
        sys.exit(
            "torch and transformers required for --distilbert.\n"
            "Install: pip install torch transformers"
        )

    local_dir = MODELS_DIR / "distilbert"
    if local_dir.exists():
        source = str(local_dir)
        le_path = local_dir / "label_encoder.pkl"
    else:
        source = HF_REPO
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            sys.exit(
                "huggingface_hub required to download from the Hub.\n"
                "Install: pip install huggingface_hub"
            )
        le_path = Path(hf_hub_download(repo_id=HF_REPO, filename="label_encoder.pkl"))

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()

    with open(le_path, "rb") as f:
        le = pickle.load(f)

    encodings = tokenizer(
        texts, truncation=True, padding=True, max_length=128,
        return_tensors="pt", return_token_type_ids=False,
    )
    with torch.no_grad():
        logits = model(**encodings).logits
    proba = torch.softmax(logits, dim=-1).numpy()
    classes = le.inverse_transform(range(len(le.classes_)))

    results = []
    for row in proba:
        ranked = sorted(zip(classes, row), key=lambda x: -x[1])[:top_k]
        ranked = [(cat, float(conf)) for cat, conf in ranked]
        results.append(ranked if top_k > 1 else ranked[0])
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Classify a customer support tweet into one of seven categories.",
    )
    parser.add_argument(
        "text",
        nargs="+",
        help="The tweet to classify. Quote it: python predict.py 'my tweet here'",
    )
    parser.add_argument(
        "--distilbert",
        action="store_true",
        help="Use the fine-tuned DistilBERT instead of the baseline.",
    )
    parser.add_argument(
        "--top-3",
        action="store_true",
        help="Show the top 3 predictions with their confidences.",
    )
    args = parser.parse_args()

    text = " ".join(args.text)
    top_k = 3 if args.top_3 else 1
    predict_fn = predict_distilbert if args.distilbert else predict_baseline

    results = predict_fn([text], top_k=top_k)
    result = results[0]

    if top_k == 1:
        category, confidence = result
        print(f"{category} ({confidence:.1%})")
    else:
        for category, confidence in result:
            print(f"{category:12s} {confidence:.1%}")


if __name__ == "__main__":
    main()
