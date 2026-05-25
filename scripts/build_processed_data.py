"""Build audit-ready processed Quran dataset files.

Usage:
    python scripts/build_processed_data.py
    python scripts/build_processed_data.py --input data/Dataset-Verse-by-Verse.xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import load_data_bundle, export_processed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None, help="Optional path to Quran Excel/CSV dataset")
    parser.add_argument("--out", type=str, default=None, help="Output directory for processed CSV")
    args = parser.parse_args()

    bundle = load_data_bundle(args.input)
    paths = export_processed(bundle, args.out)
    print("Processed dataset written:")
    for label, path in paths.items():
        print(f"  {label}: {path}")
    print("\nImportant: theme labels are assistive unless an audited theme column exists in the source data.")


if __name__ == "__main__":
    main()
