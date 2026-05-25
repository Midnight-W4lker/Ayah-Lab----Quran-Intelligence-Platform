# Transformer Training Fix

If you see:

```text
TypeError: TrainingArguments.__init__() got an unexpected keyword argument 'evaluation_strategy'
```

replace `scripts/train_transformer_optional.py` with the fixed version in this package. The fixed script inspects your installed Hugging Face `transformers` version and uses either `eval_strategy` or `evaluation_strategy` automatically.

Recommended command:

```bash
pip install -U -r requirements-transformer.txt
python scripts/train_transformer_optional.py --epochs 2 --batch-size 8
```

Notes:

- The `UNEXPECTED` and `MISSING` load report lines are not the crash. They appear because the DistilBERT base checkpoint is being adapted for sequence classification; the classification head is newly initialized and must be trained.
- The Hugging Face unauthenticated warning is also not fatal. You can ignore it for public models, or set `HF_TOKEN` for better rate limits.
- The trained checkpoint is saved to `models/bert_model/` so the app setup checker detects it.
- This remains assistive theme classification unless you train using reviewed/audited labels.
