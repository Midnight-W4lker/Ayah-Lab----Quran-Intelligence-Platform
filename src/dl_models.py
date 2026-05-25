from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

NON_WORD_RE = re.compile(r"[^a-z0-9\s']+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Normalize English translation text for model input only.

    The Quranic Arabic text is never cleaned, altered, or used as a mutable target here.
    """
    text = str(text or "").lower().strip()
    text = NON_WORD_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


@dataclass
class VocabConfig:
    max_vocab: int = 20000
    max_seq_len: int = 96
    min_freq: int = 1


def build_vocab(texts: Sequence[str], config: VocabConfig) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(clean_text(text).split())
    tokens = [tok for tok, count in counter.most_common(config.max_vocab - 2) if count >= config.min_freq]
    return {"<PAD>": 0, "<UNK>": 1, **{tok: i + 2 for i, tok in enumerate(tokens)}}


def texts_to_tensor(texts: Sequence[str], word2idx: dict[str, int], max_seq_len: int) -> torch.LongTensor:
    rows: List[List[int]] = []
    for text in texts:
        tokens = clean_text(text).split()[:max_seq_len]
        ids = [word2idx.get(tok, 1) for tok in tokens]
        if len(ids) < max_seq_len:
            ids += [0] * (max_seq_len - len(ids))
        rows.append(ids)
    return torch.LongTensor(rows)


class AyahMLP(nn.Module):
    """TF-IDF -> Dense neural network baseline.

    Demonstrates linear layers, ReLU, batch normalization, dropout, and Adam training.
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: Sequence[int] = (512, 256, 128), dropout: float = 0.40):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.extend([
                nn.Linear(prev, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = hidden
        layers.append(nn.Linear(prev, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.float())


class AyahTextCNN(nn.Module):
    """Embedding -> multi-kernel Conv1D -> global max pool -> classifier.

    Demonstrates word embeddings, CNN feature extraction, n-gram windows, max pooling,
    and dropout regularization for NLP classification.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        num_filters: int = 128,
        kernel_sizes: Sequence[int] = (2, 3, 4, 5),
        dropout: float = 0.50,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim, num_filters, kernel_size=k),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
            )
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x.long()).permute(0, 2, 1)
        pooled = []
        for conv in self.convs:
            features = conv(embedded)
            features = F.adaptive_max_pool1d(features, 1).squeeze(2)
            pooled.append(features)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


class AyahBiLSTM(nn.Module):
    """Embedding -> bidirectional LSTM -> attention pooling -> classifier.

    Demonstrates recurrent sequence modeling, contextual hidden states, and simple
    attention pooling over tokens.
    """

    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.45):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
            num_layers=1,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).float()
        embedded = self.embedding(x.long())
        outputs, _ = self.lstm(embedded)
        scores = self.attn(outputs).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = (outputs * weights).sum(dim=1)
        return self.fc(self.dropout(context))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
