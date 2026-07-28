"""
Baseline classifier: predicts manipulation_type from viral_caption_guess
text alone, using classic TF-IDF + Logistic Regression. No deep learning --
this is your baseline number to beat with fancier models later.

USAGE:
    pip install scikit-learn pandas --break-system-packages
    python baseline_classifier.py --in data/labeled_with_images.jsonl

Excludes the "other" class (residual/unclassified) and any class with too
few examples to split reliably, then reports per-class precision/recall/F1
plus overall accuracy on a held-out test set.
"""

import argparse
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

MIN_CLASS_SIZE = 20  # classes smaller than this get dropped -- too few to split train/test reliably


def load_data(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            post = json.loads(line)
            text = post.get("viral_caption_guess") or post.get("title") or ""
            label = post.get("manipulation_type")
            if text and label:
                rows.append({"text": text, "label": label})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="data/labeled_with_images.jsonl")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_data(args.in_path)
    print(f"Loaded {len(df)} labeled examples.\n")

    # Drop residual/unclassified and tiny classes
    df = df[df["label"] != "other"]
    class_counts = df["label"].value_counts()
    print("Class sizes before filtering:")
    print(class_counts, "\n")

    valid_classes = class_counts[class_counts >= MIN_CLASS_SIZE].index
    dropped = class_counts[class_counts < MIN_CLASS_SIZE]
    if len(dropped) > 0:
        print(f"Dropping classes with < {MIN_CLASS_SIZE} examples: {list(dropped.index)}\n")
    df = df[df["label"].isin(valid_classes)]

    print(f"Final dataset size: {len(df)} examples across {df['label'].nunique()} classes.\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)

    print("=" * 70)
    print("BASELINE RESULTS (TF-IDF + Logistic Regression)")
    print("=" * 70)
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion matrix (rows=true, cols=predicted):")
    labels_sorted = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted)
    print(cm_df)

    print("\nUse the weighted-avg F1 score above as your baseline number.")
    print("Any deep learning model (BanglaBERT etc.) should be compared against this.")


if __name__ == "__main__":
    main()
