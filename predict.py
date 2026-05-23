#!/usr/bin/env python3
"""
Classify a customer support tweet into one of seven categories.

Usage:
    python predict.py "I've been overcharged on my last bill"
    python predict.py --distilbert "Your app keeps crashing"
    python predict.py --top-3 "Where is my package?"

The baseline (TF-IDF + Logistic Regression, 1.9 MB) is the default. It runs
CPU-only in milliseconds. Pass --distilbert to use the fine-tuned transformer
instead; that requires the distilbert/ folder under models/ and torch installed.
"""

import argparse
import pickle
import sys
from pathlib import Path


MODELS_DIR = Path(__file__).parent / "models"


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
    """Same shape of return as predict_baseline."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError:
        sys.exit(
            "torch and transformers required for --distilbert.\n"
            "Install: pip install torch transformers"
        )

    distilbert_dir = MODELS_DIR / "distilbert"
    if not distilbert_dir.exists():
        sys.exit(
            f"DistilBERT model not found at {distilbert_dir}.\n"
            "Train it via the notebook, or omit --distilbert to use the baseline."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(distilbert_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(distilbert_dir))
    model.eval()

    with open(distilbert_dir / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    encodings = tokenizer(
        texts, truncation=True, padding=True, max_length=128, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(**encodings).logits
    proba = torch.softmax(logits, dim=-1).numpy()
    classes = le.inverse_transform(range(len(le.classes_)))

    results = []
    for row in proba:
        ranked = sorted(zip(classes, row), key=lambda x: -x[1])[:top_k]
        # Convert numpy floats to plain floats for cleaner printing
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

    # Join arguments in case the user didn't quote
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
