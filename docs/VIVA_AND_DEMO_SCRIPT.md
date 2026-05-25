# Viva and Demo Script

## 30-second project intro

My project is AyahLab DL, a Quran-respectful deep learning NLP platform. It uses a complete verse-by-verse Quran dataset and applies neural text classification models to assist theme-based search and navigation. The important boundary is that the model does not produce tafsir or fatwa; it only provides assistive computational labels and always keeps the original ayah reference visible.

## What makes it a deep learning project?

I implemented and documented multiple neural architectures:

- MLP baseline using TF-IDF features
- TextCNN using embeddings and Conv1D filters
- BiLSTM with attention pooling
- optional Transformer fine-tuning with DistilBERT/BERT

The pipeline uses CrossEntropyLoss, AdamW, Dropout, BatchNorm, early stopping, stratified train/validation/test split, and macro-F1 evaluation.

## Why this dataset?

The dataset is meaningful and complete: 6,236 ayahs, 114 surahs, and 30 juz. It includes Arabic text, English translations, metadata, and source links. This makes it suitable for a serious NLP interface and careful model experimentation.

## Main technical challenge

The biggest challenge was label governance. The dataset has Makki/Madani classification, but not verified verse-level theme labels. So instead of pretending generated labels are truth, I designed a transparent assistive taxonomy and separated weak labels from audited labels. The project can train in assistive mode for lab demonstration, but serious supervised training requires an `AuditedTheme` column.

## Demo flow

1. Open Overview and show dataset coverage.
2. Open Quran Explorer and filter by Surah/Juz/theme.
3. Search for a word like `mercy`, `patience`, or a reference like `2:255`.
4. Open Theme Atlas and show descriptions/cautions.
5. Open Deep Learning Final Project page and explain model architectures.
6. Open Pipeline & QA to show integrity checks.
7. Mention GitHub-ready docs and training scripts.

## Strong closing line

The value of this project is that it combines deep learning, NLP, deployment, and ethical AI design in a domain where correctness and respect matter as much as model accuracy.
