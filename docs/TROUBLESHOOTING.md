# Troubleshooting

## Streamlit + PyTorch watcher warning

If you see logs like:

```text
Examining the path of torch.classes raised ... Tried to instantiate class '__path__._path'
```

This is a Streamlit file-watcher/PyTorch interaction. The app now disables Streamlit's file watcher in `.streamlit/config.toml`:

```toml
[server]
headless = true
runOnSave = false
fileWatcherType = "none"
```

Run normally:

```bash
streamlit run app.py
```

If your local Streamlit ignores the project config, run:

```bash
streamlit run app.py --server.fileWatcherType none
```

## PyArrow dataframe warning

If you see a warning about Arrow conversion and a column such as `Parameters`, it means Streamlit tried to serialize mixed display values, for example integers plus an em dash placeholder. The app now normalizes mixed-type display tables before rendering them.

## Transformer training

The Transformer/BERT checkpoint is optional. MLP and TextCNN artifacts are enough for the DL lab demo. Train the optional transformer only when needed:

```bash
python scripts/train_transformer_optional.py --epochs 2 --batch-size 8
```
