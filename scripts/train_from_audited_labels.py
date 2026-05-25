"""Train a lightweight supervised theme classifier only from audited labels.

This script intentionally refuses to train from the app's weak assistive tags.
Add a reviewed `AuditedTheme` or `Theme` column to the dataset first.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_pipeline import load_data_bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--model-out", type=str, default="models/audited_theme_tfidf_lr.joblib")
    parser.add_argument("--report-out", type=str, default="reports/audited_theme_model_report.json")
    args = parser.parse_args()

    bundle = load_data_bundle(args.input)
    df = bundle.df.copy()
    if "audited_theme" not in df.columns or not df["audited_theme"].astype(str).str.strip().ne("").any():
        raise SystemExit("Refusing to train: no non-empty AuditedTheme/Theme column found. Add reviewed labels first.")

    labeled = df[df["audited_theme"].astype(str).str.strip().ne("")].copy()
    counts = labeled["audited_theme"].value_counts()
    too_small = counts[counts < 3]
    if not too_small.empty:
        raise SystemExit("Refusing to train: each audited theme needs at least 3 examples. Too small: " + too_small.to_string())

    X = labeled["english_translation"].astype(str) + " " + labeled["surah_name_english"].astype(str)
    y = labeled["audited_theme"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=50000)),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    model_path = ROOT / args.model_out
    report_path = ROOT / args.report_out
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
