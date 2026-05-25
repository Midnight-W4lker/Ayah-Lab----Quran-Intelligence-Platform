"""Generate small local MLP/TextCNN artifacts for the AyahLab DL lab demo.

Policy note:
The included dataset does not contain scholar-reviewed verse-level themes. This script trains on
assistive rule-pipeline labels only, so outputs must be presented as study/navigation aids, not tafsir,
fatwa, or religious authority.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import export_processed, load_data_bundle
from src.dl_models import AyahMLP, AyahTextCNN, VocabConfig, build_vocab, clean_text, count_parameters, texts_to_tensor


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def load_training_frame() -> pd.DataFrame:
    processed = ROOT / "processed" / "quran_enriched_assistive_tags.csv"
    if processed.exists():
        return pd.read_csv(processed)
    bundle = load_data_bundle(enrich=True)
    export_processed(bundle)
    return bundle.df


def train_dense(model: nn.Module, X: torch.Tensor, y: torch.Tensor, epochs: int, batch_size: int, lr: float = 1e-3) -> None:
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * len(xb)
        print(f"epoch={epoch} loss={total / max(len(X), 1):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tfidf-features", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    df = load_training_frame()
    if "primary_theme" not in df.columns:
        raise SystemExit("Missing primary_theme. Build processed data first or add audited labels.")

    texts = (df["english_translation"].astype(str) + " " + df["surah_name_english"].astype(str)).map(clean_text).tolist()
    labels = df["primary_theme"].astype(str).tolist()

    le = LabelEncoder()
    y = le.fit_transform(labels)
    X_train, X_test, y_train, y_test = train_test_split(texts, y, test_size=0.20, random_state=args.seed, stratify=y)

    with (models_dir / "label_encoder.pkl").open("wb") as f:
        pickle.dump(le, f)

    # MLP baseline: TF-IDF -> dense neural network.
    tfidf = TfidfVectorizer(max_features=args.tfidf_features, ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = torch.from_numpy(tfidf.fit_transform(X_train).toarray().astype("float32"))
    X_test_tfidf = torch.from_numpy(tfidf.transform(X_test).toarray().astype("float32"))
    with (models_dir / "tfidf.pkl").open("wb") as f:
        pickle.dump(tfidf, f)

    mlp = AyahMLP(input_dim=X_train_tfidf.shape[1], num_classes=len(le.classes_), hidden_dims=(128, 64), dropout=0.25)
    train_dense(mlp, X_train_tfidf, torch.LongTensor(y_train), args.epochs, args.batch_size)
    mlp.eval()
    with torch.no_grad():
        mlp_preds = mlp(X_test_tfidf).argmax(1).numpy()
    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "input_dim": X_train_tfidf.shape[1],
            "num_classes": len(le.classes_),
            "hidden_dims": (128, 64),
            "classes": le.classes_.tolist(),
            "label_policy": "assistive_rule_pipeline_demo",
        },
        models_dir / "mlp_model.pt",
    )

    # TextCNN: vocabulary -> embeddings -> convolutional sequence classifier.
    vocab_config = VocabConfig(max_vocab=4000, max_seq_len=72)
    word2idx = build_vocab(X_train, vocab_config)
    with (models_dir / "word2idx.pkl").open("wb") as f:
        pickle.dump({"word2idx": word2idx, "max_seq_len": vocab_config.max_seq_len}, f)

    X_train_idx = texts_to_tensor(X_train, word2idx, vocab_config.max_seq_len)
    X_test_idx = texts_to_tensor(X_test, word2idx, vocab_config.max_seq_len)
    cnn = AyahTextCNN(vocab_size=len(word2idx), num_classes=len(le.classes_), embed_dim=64, num_filters=48, dropout=0.35)
    train_dense(cnn, X_train_idx, torch.LongTensor(y_train), args.epochs, args.batch_size)
    cnn.eval()
    with torch.no_grad():
        cnn_preds = cnn(X_test_idx).argmax(1).numpy()
    torch.save(
        {
            "state_dict": cnn.state_dict(),
            "vocab_size": len(word2idx),
            "num_classes": len(le.classes_),
            "max_seq_len": vocab_config.max_seq_len,
            "embed_dim": 64,
            "num_filters": 48,
            "classes": le.classes_.tolist(),
            "label_policy": "assistive_rule_pipeline_demo",
        },
        models_dir / "cnn_model.pt",
    )

    bert_dir = models_dir / "bert_model"
    bert_dir.mkdir(exist_ok=True)
    (bert_dir / "README.md").write_text(
        "# Optional Transformer/BERT model\n\n"
        "This folder is intentionally not a fabricated BERT checkpoint. Run "
        "`python scripts/train_transformer_optional.py` on a GPU/internet-enabled machine "
        "to create a real transformer checkpoint here.\n",
        encoding="utf-8",
    )

    report = {
        "project": "AyahLab DL Final Project",
        "created_at_unix": int(time.time()),
        "label_policy": "assistive_rule_pipeline_demo_not_tafsir_or_fatwa",
        "rows": int(len(df)),
        "classes": le.classes_.tolist(),
        "models": {
            "mlp": {
                "architecture": "TF-IDF -> MLP",
                "accuracy": float(accuracy_score(y_test, mlp_preds)),
                "macro_f1": float(f1_score(y_test, mlp_preds, average="macro")),
                "parameters": count_parameters(mlp),
            },
            "cnn": {
                "architecture": "Embedding -> TextCNN",
                "accuracy": float(accuracy_score(y_test, cnn_preds)),
                "macro_f1": float(f1_score(y_test, cnn_preds, average="macro")),
                "parameters": count_parameters(cnn),
            },
            "bert_model": {
                "status": "optional_not_generated",
                "note": "Use scripts/train_transformer_optional.py for a real transformer checkpoint.",
            },
        },
    }
    (reports_dir / "dl_training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Generated: label_encoder.pkl, tfidf.pkl, word2idx.pkl, mlp_model.pt, cnn_model.pt")
    print("Reminder: these are assistive weak-label demo models, not tafsir/fatwa models.")


if __name__ == "__main__":
    main()
