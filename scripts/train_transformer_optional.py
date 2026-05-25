"""Optional Transformer fine-tuning script for AyahLab.

Run only when you have enough compute. This script is intentionally separate from the
main project so the app remains lightweight.

Example:
    python scripts/train_transformer_optional.py --label-mode assistive --model-name distilbert-base-uncased --epochs 2

For serious Quranic theme classification, prefer `--label-mode audited` after review.

This version is compatible with both older and newer Hugging Face Transformers
TrainingArguments APIs. Some versions use `evaluation_strategy`; newer versions
use `eval_strategy`.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.data_pipeline import load_data_bundle
from src.dl_models import clean_text
from scripts.train_deep_learning_models import prepare_labels, set_seed


class AyahHFDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item


def make_training_args(out_dir: Path, args: argparse.Namespace) -> TrainingArguments:
    """Build TrainingArguments across Transformers versions.

    Transformers changed the evaluation argument name in newer releases. Rather
    than forcing a specific library version, we inspect the installed signature
    and pass only supported keyword arguments.
    """
    supported = set(inspect.signature(TrainingArguments.__init__).parameters)

    kwargs = {
        "output_dir": str(out_dir),
        "learning_rate": 2e-5,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "num_train_epochs": args.epochs,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "logging_steps": 50,
        "report_to": [],
        "seed": args.seed,
    }

    # Compatibility fix: old Transformers uses evaluation_strategy, newer uses eval_strategy.
    if "eval_strategy" in supported:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = "epoch"
    else:
        # Extremely old/unusual install: continue without scheduled evaluation.
        kwargs.pop("load_best_model_at_end", None)
        kwargs.pop("metric_for_best_model", None)
        print("[warning] This Transformers version has no eval/evaluation strategy argument; training will run without epoch evaluation.")

    # Remove keys unsupported by the installed version.
    kwargs = {k: v for k, v in kwargs.items() if k in supported}

    # load_best_model_at_end requires matching save/eval strategy in supported versions.
    if "load_best_model_at_end" in kwargs and not ("eval_strategy" in kwargs or "evaluation_strategy" in kwargs):
        kwargs.pop("load_best_model_at_end", None)
        kwargs.pop("metric_for_best_model", None)

    return TrainingArguments(**kwargs)


def make_trainer(model, training_args, train_ds, test_ds, tokenizer):
    """Create Trainer while handling tokenizer/processing_class API differences."""
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": test_ds,
    }
    trainer_supported = set(inspect.signature(Trainer.__init__).parameters)
    if "processing_class" in trainer_supported:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_supported:
        trainer_kwargs["tokenizer"] = tokenizer
    return Trainer(**trainer_kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--label-mode", choices=["assistive", "audited"], default="assistive")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)

    bundle = load_data_bundle(enrich=True)
    df, label_col, label_policy = prepare_labels(bundle.df, args.label_mode)
    texts = (df["english_translation"].astype(str) + " " + df["surah_name_english"].astype(str)).map(clean_text).tolist()
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).tolist())
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = AyahHFDataset(X_train, y_train, tokenizer)
    test_ds = AyahHFDataset(X_test, y_test, tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=len(le.classes_))

    # Save into the folder the app/setup checker already expects.
    out_dir = ROOT / "models" / "bert_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = make_training_args(out_dir, args)

    trainer = make_trainer(model, training_args, train_ds, test_ds, tokenizer)
    trainer.train()
    pred_output = trainer.predict(test_ds)
    preds = np.argmax(pred_output.predictions, axis=1)

    report = {
        "model_name": args.model_name,
        "label_mode": args.label_mode,
        "label_policy": label_policy,
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "classification_report": classification_report(
            y_test, preds, target_names=le.classes_, output_dict=True, zero_division=0
        ),
        "quran_respect_policy": "Transformer predictions are assistive only unless labels are audited.",
        "saved_model_dir": str(out_dir.relative_to(ROOT)),
    }
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Save both names for compatibility with earlier drafts/docs.
    with open(ROOT / "models" / "bert_label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    with open(ROOT / "models" / "transformer_label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    (ROOT / "reports" / "transformer_training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print("\nSaved Transformer checkpoint to: models/bert_model/")
    print("Reminder: this is assistive theme classification, not tafsir/fatwa.")


if __name__ == "__main__":
    main()
