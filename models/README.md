# Model Artifacts

This folder now includes the core local deep learning demo artifacts used by the Streamlit app:

- `label_encoder.pkl` — theme label mapping
- `tfidf.pkl` — TF-IDF vectorizer for the MLP baseline
- `word2idx.pkl` — vocabulary for sequence models
- `mlp_model.pt` — PyTorch MLP checkpoint
- `cnn_model.pt` — PyTorch TextCNN checkpoint
- `bert_model/` — optional transformer folder; not a fabricated checkpoint

Important Quran-respect policy: these checkpoints are trained on assistive rule-pipeline labels because the uploaded dataset does not include scholar-reviewed verse-level themes. They are suitable for a DL lab demonstration and UI inference demo, but they are not tafsir, fatwa, or religious authority. For production supervised training, add a reviewed `AuditedTheme` or `Theme` column first.
