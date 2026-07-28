"""
Fine-tunes BanglaBERT (csebuetnlp/banglabert) for manipulation_type
classification on viral_caption_guess text. Directly comparable to
baseline_classifier.py -- same train/test split logic, same classes,
same evaluation metrics -- so you can report an apples-to-apples
before/after comparison.

USAGE:
    pip install transformers datasets torch scikit-learn pandas --break-system-packages
    python finetune_banglabert.py --in data/labeled_with_images.jsonl --epochs 4

NOTE: This will be slow on CPU (expect 20-40+ min for a few epochs on ~1500
train examples). If you have access to a GPU (e.g. free Google Colab), it's
worth running there instead -- same script, just run in a Colab notebook
cell with `!python finetune_banglabert.py ...` after uploading your data file.

Model checkpoints are saved to ./banglabert_manipulation_model/
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from transformers import DataCollatorWithPadding
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

MIN_CLASS_SIZE = 20
MODEL_NAME = "csebuetnlp/banglabert"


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


def compute_metrics(eval_pred, label_encoder):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    label_names = label_encoder.classes_
    report = classification_report(
        labels, preds, target_names=label_names, output_dict=True, zero_division=0
    )
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="data/labeled_with_images.jsonl")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-dir", default="./banglabert_manipulation_model")
    args = parser.parse_args()

    df = load_data(args.in_path)
    df = df[df["label"] != "other"]
    class_counts = df["label"].value_counts()
    valid_classes = class_counts[class_counts >= MIN_CLASS_SIZE].index
    df = df[df["label"].isin(valid_classes)].reset_index(drop=True)

    print(f"Training on {len(df)} examples across {df['label'].nunique()} classes.\n")

    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df["label"])

    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=df["label"]
    )

    print("Loading tokenizer and model (first run will download ~500MB)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label_encoder.classes_)
    )

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
    test_ds = Dataset.from_pandas(test_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    
    training_args = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        logging_steps=20,
        report_to="none",
        learning_rate=2e-5,
    )
    from torch.nn import CrossEntropyLoss
    import torch
    

    class_counts_train = train_df["label_id"].value_counts().sort_index()
    class_weights = torch.tensor(
        [1.0 / class_counts_train[i] for i in range(len(label_encoder.classes_))],
        dtype=torch.float
    )
    class_weights = class_weights / class_weights.sum() * len(label_encoder.classes_)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = CrossEntropyLoss(weight=class_weights.to(logits.device))
            loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss
    
    trainer =WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=lambda p: compute_metrics(p, label_encoder),
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    print("\nStarting fine-tuning...\n")
    trainer.train()

    print("\n" + "=" * 70)
    print("FINAL EVALUATION (BanglaBERT fine-tuned)")
    print("=" * 70)
    metrics = trainer.evaluate()
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Full classification report + confusion matrix, same format as baseline
    preds_output = trainer.predict(test_ds)
    preds = np.argmax(preds_output.predictions, axis=1)
    true_labels = test_df["label_id"].values

    print("\nPer-class report:")
    print(classification_report(true_labels, preds, target_names=label_encoder.classes_, zero_division=0))

    print("Confusion matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(true_labels, preds)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    print(cm_df)

    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"\nModel saved to {args.out_dir}")
    print("\nCompare the weighted_f1 above directly against your baseline_classifier.py result.")


if __name__ == "__main__":
    main()
