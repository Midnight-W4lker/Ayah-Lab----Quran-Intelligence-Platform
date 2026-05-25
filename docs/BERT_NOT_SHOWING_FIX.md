# BERT trained but not showing in the app

This usually happens for one of two reasons:

1. **The checkpoint was trained in a different project folder.**
   Example: you trained inside `ayah_lab_dl_final_project`, then launched Streamlit from `ayah_lab_dl_final_project v2`.

2. **The Transformer script failed before saving in the active folder.**
   Some Transformers versions no longer accept `tokenizer=` in `Trainer(...)`; this project version handles both `tokenizer` and `processing_class` automatically.

## Check whether the active folder has BERT

```bash
python scripts/check_bert_ready.py
```

The folder is ready when it contains at least:

```text
models/bert_model/config.json
models/bert_model/model.safetensors  # or pytorch_model.bin
models/bert_model/vocab.txt          # or tokenizer.json
reports/transformer_training_report.json
```

## Copy the checkpoint from the old folder into v2

From inside `ayah_lab_dl_final_project v2`:

```powershell
Copy-Item -Recurse -Force "..\ayah_lab_dl_final_project\models\bert_model\*" ".\models\bert_model\"
Copy-Item -Force "..\ayah_lab_dl_final_project\reports\transformer_training_report.json" ".\reports\transformer_training_report.json"
```

Then restart Streamlit:

```bash
streamlit run app.py --server.fileWatcherType none
```

## Retrain BERT in the current folder

```bash
python scripts/train_transformer_optional.py --epochs 2 --batch-size 8
```

Then verify:

```bash
python scripts/check_bert_ready.py
```
