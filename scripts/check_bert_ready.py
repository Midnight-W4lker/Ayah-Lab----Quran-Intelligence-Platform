from __future__ import annotations
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
bert_dir = ROOT / "models" / "bert_model"
report = ROOT / "reports" / "transformer_training_report.json"
required_any_weights = ["model.safetensors", "pytorch_model.bin", "tf_model.h5"]
required_any_tokenizer = ["tokenizer.json", "vocab.txt", "spiece.model"]

print(f"Project root: {ROOT}")
print(f"BERT folder:  {bert_dir}")
print()

checks = {
    "bert folder exists": bert_dir.exists(),
    "config.json exists": (bert_dir / "config.json").exists(),
    "model weights exist": any((bert_dir / name).exists() for name in required_any_weights),
    "tokenizer files exist": any((bert_dir / name).exists() for name in required_any_tokenizer),
    "transformer metrics report exists": report.exists(),
}

for name, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'} - {name}")

if bert_dir.exists():
    print("\nFiles in models/bert_model:")
    for path in sorted(bert_dir.iterdir()):
        print(" -", path.name)

if report.exists():
    print("\nMetrics summary:")
    data = json.loads(report.read_text(encoding="utf-8"))
    print(" model_name:", data.get("model_name"))
    print(" accuracy:", data.get("accuracy"))
    print(" macro_f1:", data.get("macro_f1"))

ready = all(checks.values())
print("\nBERT READY FOR APP:" , "YES" if ready else "NO")
if not ready:
    print("\nFix hints:")
    print("1) Make sure you are inside the same project folder that Streamlit is running.")
    print("2) If you trained in another folder, copy that folder's models/bert_model contents here.")
    print("3) Run: python scripts/train_transformer_optional.py --epochs 2 --batch-size 8")
