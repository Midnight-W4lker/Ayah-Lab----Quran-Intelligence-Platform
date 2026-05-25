from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List
import pickle

import numpy as np
import torch

from .dl_models import AyahMLP, AyahTextCNN, clean_text, texts_to_tensor

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def artifact_status() -> List[Dict[str, str]]:
    """Return UI-friendly model artifact status without pretending optional files are required."""
    items = [
        ("models/label_encoder.pkl", "Core", "Theme label mapping for MLP/CNN outputs."),
        ("models/tfidf.pkl", "Core", "TF-IDF vectorizer used by the MLP baseline."),
        ("models/mlp_model.pt", "Core", "PyTorch MLP checkpoint."),
        ("models/word2idx.pkl", "Core", "Vocabulary for sequence models."),
        ("models/cnn_model.pt", "Core", "PyTorch TextCNN checkpoint."),
        ("models/bert_model/", "Optional", "Transformer/BERT checkpoint folder. Train separately for a real BERT model."),
    ]
    rows: List[Dict[str, str]] = []
    for rel, kind, note in items:
        path = ROOT_DIR / rel
        if rel.endswith("bert_model/"):
            has_real_checkpoint = any((path / name).exists() for name in ["pytorch_model.bin", "model.safetensors", "config.json"])
            if has_real_checkpoint:
                status = "Ready"
            elif path.exists():
                status = "Optional folder present"
            else:
                status = "Optional missing"
        else:
            status = "Ready" if path.exists() else "Missing"
        rows.append({"Artifact": rel, "Type": kind, "Status": status, "Purpose": note})
    return rows


def core_artifacts_ready() -> bool:
    required = ["label_encoder.pkl", "tfidf.pkl", "mlp_model.pt", "word2idx.pkl", "cnn_model.pt"]
    return all((MODELS_DIR / name).exists() for name in required)


@lru_cache(maxsize=1)
def _label_encoder():
    return _load_pickle(MODELS_DIR / "label_encoder.pkl")


@lru_cache(maxsize=1)
def _tfidf():
    return _load_pickle(MODELS_DIR / "tfidf.pkl")


@lru_cache(maxsize=1)
def _word2idx_bundle() -> Dict[str, Any]:
    bundle = _load_pickle(MODELS_DIR / "word2idx.pkl")
    if isinstance(bundle, dict) and "word2idx" in bundle:
        return bundle
    return {"word2idx": bundle, "max_seq_len": 96}


@lru_cache(maxsize=1)
def _mlp_model() -> AyahMLP:
    checkpoint = torch.load(MODELS_DIR / "mlp_model.pt", map_location="cpu")
    input_dim = int(checkpoint.get("input_dim", 0))
    num_classes = int(checkpoint.get("num_classes", len(_label_encoder().classes_)))
    hidden_dims = tuple(checkpoint.get("hidden_dims", (512, 256, 128)))
    model = AyahMLP(input_dim=input_dim, num_classes=num_classes, hidden_dims=hidden_dims)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@lru_cache(maxsize=1)
def _cnn_model() -> AyahTextCNN:
    checkpoint = torch.load(MODELS_DIR / "cnn_model.pt", map_location="cpu")
    vocab_size = int(checkpoint.get("vocab_size", len(_word2idx_bundle()["word2idx"])))
    num_classes = int(checkpoint.get("num_classes", len(_label_encoder().classes_)))
    embed_dim = int(checkpoint.get("embed_dim", 128))
    num_filters = int(checkpoint.get("num_filters", 128))
    model = AyahTextCNN(vocab_size=vocab_size, num_classes=num_classes, embed_dim=embed_dim, num_filters=num_filters)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def _topk_from_logits(logits: torch.Tensor, classes: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
    probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
    idxs = np.argsort(probs)[::-1][:top_k]
    return [{"theme": str(classes[i]), "confidence": float(probs[i])} for i in idxs]


def predict_available_models(text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Run available local DL models on English translation text.

    These predictions inherit the project policy: assistive navigation only, not tafsir/fatwa.
    """
    if not text or not text.strip():
        return []
    clean = clean_text(text)
    le = _label_encoder()
    outputs: List[Dict[str, Any]] = []

    if (MODELS_DIR / "mlp_model.pt").exists() and (MODELS_DIR / "tfidf.pkl").exists():
        vector = _tfidf().transform([clean]).toarray().astype("float32")
        with torch.no_grad():
            logits = _mlp_model()(torch.from_numpy(vector))
        outputs.append({"model": "MLP + TF-IDF", "top_predictions": _topk_from_logits(logits, le.classes_, top_k)})

    if (MODELS_DIR / "cnn_model.pt").exists() and (MODELS_DIR / "word2idx.pkl").exists():
        bundle = _word2idx_bundle()
        ids = texts_to_tensor([clean], bundle["word2idx"], int(bundle.get("max_seq_len", 96)))
        with torch.no_grad():
            logits = _cnn_model()(ids)
        outputs.append({"model": "TextCNN", "top_predictions": _topk_from_logits(logits, le.classes_, top_k)})

    return outputs
