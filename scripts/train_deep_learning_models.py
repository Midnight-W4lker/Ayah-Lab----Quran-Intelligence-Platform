"""Train deep learning classifiers for AyahLab.

Important Quran-respectful policy:
- `--label-mode audited` trains only on human-reviewed `AuditedTheme` / `Theme` labels.
- `--label-mode assistive` trains on transparent weak labels produced by the taxonomy pipeline.
  This is acceptable for a DL lab demonstration, but the output must be presented as
  assistive theme navigation, not tafsir, fatwa, or religious authority.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from src.data_pipeline import load_data_bundle
from src.dl_models import (
    AyahBiLSTM,
    AyahMLP,
    AyahTextCNN,
    VocabConfig,
    build_vocab,
    clean_text,
    count_parameters,
    texts_to_tensor,
)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_labels(df: pd.DataFrame, label_mode: str) -> tuple[pd.DataFrame, str, str]:
    if label_mode == "audited":
        if "audited_theme" not in df.columns or not df["audited_theme"].astype(str).str.strip().ne("").any():
            raise SystemExit("No audited labels found. Add a reviewed `AuditedTheme` or `Theme` column first.")
        label_col = "audited_theme"
        policy = "human_reviewed_labels"
    else:
        label_col = "primary_theme"
        policy = "weak_assistive_theme_labels_for_lab_demo"
    out = df[df[label_col].astype(str).str.strip().ne("")].copy()
    counts = out[label_col].value_counts()
    too_small = counts[counts < 4]
    if not too_small.empty:
        raise SystemExit("Each class needs at least 4 samples for stratified train/val/test split. Too small:\n" + too_small.to_string())
    return out, label_col, policy


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer | None, device: torch.device) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_count = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += float(loss.item()) * len(xb)
        total_correct += int((logits.argmax(1) == yb).sum().item())
        total_count += len(xb)
    return {"loss": total_loss / max(total_count, 1), "accuracy": total_correct / max(total_count, 1)}


def train_torch_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
) -> tuple[nn.Module, dict[str, Any], np.ndarray]:
    model = model.to(device)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    history: list[dict[str, float]] = []
    best_state = None
    best_val = float("inf")
    patience, bad_epochs = 6, 0
    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(model, train_loader, criterion, optimizer, device)
        val_stats = run_epoch(model, val_loader, criterion, None, device)
        scheduler.step(val_stats["loss"])
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
        }
        history.append(row)
        print(json.dumps(row, indent=None))
        if val_stats["loss"] < best_val:
            best_val = val_stats["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(X_test.to(device))
        preds = logits.argmax(1).cpu().numpy()
    return model, {"history": history, "best_val_loss": best_val}, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Optional dataset path. Defaults to data/Dataset-Verse-by-Verse.xlsx")
    parser.add_argument("--label-mode", choices=["assistive", "audited"], default="assistive")
    parser.add_argument("--models", nargs="+", default=["mlp", "cnn", "bilstm"], choices=["mlp", "cnn", "bilstm"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run a small/fast demo configuration.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_data_bundle(args.input, enrich=True)
    df, label_col, label_policy = prepare_labels(bundle.df, args.label_mode)

    texts = (df["english_translation"].astype(str) + " " + df["surah_name_english"].astype(str)).map(clean_text).tolist()
    labels = df[label_col].astype(str).tolist()

    le = LabelEncoder()
    y = le.fit_transform(labels)
    X_train, X_temp, y_train, y_temp = train_test_split(texts, y, test_size=0.30, random_state=args.seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=args.seed, stratify=y_temp)

    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    with open(models_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    y_train_t = torch.LongTensor(y_train)
    y_val_t = torch.LongTensor(y_val)
    y_test_t = torch.LongTensor(y_test)
    num_classes = len(le.classes_)
    report: dict[str, Any] = {
        "project": "AyahLab DL Final Project",
        "label_mode": args.label_mode,
        "label_policy": label_policy,
        "quran_respect_policy": "Model outputs are assistive theme-navigation labels only unless trained from audited labels; they are not tafsir/fatwa.",
        "dataset": {
            "rows": int(len(df)),
            "classes": le.classes_.tolist(),
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "device": str(device),
        "models": {},
    }

    if "mlp" in args.models:
        print("\n=== Training MLP baseline ===")
        max_features = 2500 if args.quick else 8000
        tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
        X_train_tfidf = torch.FloatTensor(tfidf.fit_transform(X_train).toarray())
        X_val_tfidf = torch.FloatTensor(tfidf.transform(X_val).toarray())
        X_test_tfidf = torch.FloatTensor(tfidf.transform(X_test).toarray())
        model = AyahMLP(input_dim=X_train_tfidf.shape[1], num_classes=num_classes, hidden_dims=(256, 128) if args.quick else (512, 256, 128))
        model, info, preds = train_torch_model(model, X_train_tfidf, y_train_t, X_val_tfidf, y_val_t, X_test_tfidf, y_test_t, device, args.epochs, args.batch_size, 1e-3, 1e-4)
        torch.save({"state_dict": model.state_dict(), "input_dim": X_train_tfidf.shape[1], "num_classes": num_classes}, models_dir / "mlp_model.pt")
        joblib.dump(tfidf, models_dir / "tfidf.pkl")
        report["models"]["mlp"] = {
            "architecture": "TF-IDF -> Linear/ReLU/BatchNorm/Dropout MLP",
            "parameters": count_parameters(model),
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average="macro")),
            "history": info["history"],
            "classification_report": classification_report(y_test, preds, target_names=le.classes_, output_dict=True, zero_division=0),
        }

    vocab_config = VocabConfig(max_vocab=6000 if args.quick else 20000, max_seq_len=72 if args.quick else 96)
    word2idx = build_vocab(X_train, vocab_config)
    with open(models_dir / "word2idx.pkl", "wb") as f:
        pickle.dump({"word2idx": word2idx, "max_seq_len": vocab_config.max_seq_len}, f)
    X_train_idx = texts_to_tensor(X_train, word2idx, vocab_config.max_seq_len)
    X_val_idx = texts_to_tensor(X_val, word2idx, vocab_config.max_seq_len)
    X_test_idx = texts_to_tensor(X_test, word2idx, vocab_config.max_seq_len)

    if "cnn" in args.models:
        print("\n=== Training TextCNN ===")
        model = AyahTextCNN(vocab_size=len(word2idx), num_classes=num_classes, embed_dim=96 if args.quick else 128, num_filters=64 if args.quick else 128)
        model, info, preds = train_torch_model(model, X_train_idx, y_train_t, X_val_idx, y_val_t, X_test_idx, y_test_t, device, args.epochs, args.batch_size, 1e-3, 1e-4)
        torch.save({"state_dict": model.state_dict(), "vocab_size": len(word2idx), "num_classes": num_classes, "max_seq_len": vocab_config.max_seq_len}, models_dir / "cnn_model.pt")
        report["models"]["cnn"] = {
            "architecture": "Embedding -> multi-kernel Conv1D -> GlobalMaxPool -> Dropout -> Classifier",
            "parameters": count_parameters(model),
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average="macro")),
            "history": info["history"],
            "classification_report": classification_report(y_test, preds, target_names=le.classes_, output_dict=True, zero_division=0),
        }

    if "bilstm" in args.models:
        print("\n=== Training BiLSTM + Attention ===")
        model = AyahBiLSTM(vocab_size=len(word2idx), num_classes=num_classes, embed_dim=96 if args.quick else 128, hidden_dim=96 if args.quick else 128)
        model, info, preds = train_torch_model(model, X_train_idx, y_train_t, X_val_idx, y_val_t, X_test_idx, y_test_t, device, args.epochs, args.batch_size, 8e-4, 1e-4)
        torch.save({"state_dict": model.state_dict(), "vocab_size": len(word2idx), "num_classes": num_classes, "max_seq_len": vocab_config.max_seq_len}, models_dir / "bilstm_model.pt")
        report["models"]["bilstm"] = {
            "architecture": "Embedding -> BiLSTM -> attention pooling -> Dropout -> Classifier",
            "parameters": count_parameters(model),
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average="macro")),
            "history": info["history"],
            "classification_report": classification_report(y_test, preds, target_names=le.classes_, output_dict=True, zero_division=0),
        }

    report["created_at_unix"] = int(time.time())
    out_path = reports_dir / "dl_training_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved training report: {out_path}")
    print("Reminder: when label-mode=assistive, report outputs as weak-label DL demonstration only.")


if __name__ == "__main__":
    main()
