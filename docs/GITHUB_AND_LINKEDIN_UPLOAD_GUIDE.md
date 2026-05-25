# GitHub and LinkedIn Upload Guide

## 1. Prepare the repository

Open terminal inside the project folder:

```bash
cd ayah_lab_dl_final_project
```

Create a virtual environment and test the app:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 2. Verify or recreate local model artifacts

This package already includes the core local MLP/TextCNN artifacts used by the app:

```text
models/label_encoder.pkl
models/tfidf.pkl
models/word2idx.pkl
models/mlp_model.pt
models/cnn_model.pt
models/bert_model/README.md
```

To recreate the core artifacts before pushing:

```bash
python scripts/generate_model_artifacts.py --epochs 2
```

For a fuller experiment, run:

```bash
python scripts/train_deep_learning_models.py --label-mode assistive --quick --epochs 5
```

The optional BERT/Transformer model is not faked. Create it separately with `scripts/train_transformer_optional.py` on a GPU/internet-enabled machine.

## 3. Create GitHub repository

Suggested repo name:

```text
ayah-lab-dl
```

Suggested description:

```text
Quran-respectful deep learning NLP app for verse search, theme navigation, and model comparison using PyTorch and Streamlit.
```

Suggested topics:

```text
deep-learning, nlp, pytorch, streamlit, quran, text-classification, transformers, islamic-tech, data-science
```

## 4. Push to GitHub

```bash
git init
git add .
git commit -m "Add AyahLab DL final project"
git branch -M main
git remote add origin https://github.com/<your-username>/ayah-lab-dl.git
git push -u origin main
```

## 5. What to include in GitHub README screenshots

Recommended screenshots:

1. Overview dashboard
2. Quran Explorer ayah cards
3. Theme Atlas
4. Deep Learning Final Project page
5. Pipeline & QA checklist

Put screenshots in:

```text
assets/screenshots/
```

Then reference them in the README if desired.

## 6. LinkedIn post checklist

Include:

- project title
- problem solved
- dataset scale
- DL models used
- respect/ethics boundary
- GitHub link
- app screenshot
- skills/hashtags

Do not claim the app performs tafsir or religious rulings.
