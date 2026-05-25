from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import re

import numpy as np
import pandas as pd

from .taxonomy import (
    DEFAULT_THEME,
    THEME_ORDER,
    THEME_SPECS,
    normalize_arabic,
    normalize_english,
    scores_to_json,
    tag_ayah,
    tags_to_string,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = ROOT_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"

DATASET_CANDIDATES = [
    DATA_DIR / "Dataset-Verse-by-Verse.xlsx",
    ROOT_DIR / "Dataset-Verse-by-Verse.xlsx",
    DATA_DIR / "quran_dataset.xlsx",
    DATA_DIR / "quran.csv",
    ROOT_DIR / "quran.csv",
]

COLUMN_ALIASES = {
    "sr_no": ["SrNo", "sr_no", "id"],
    "juz": ["Juz", "juz"],
    "juz_name_arabic": ["JuzNameArabic", "juz_name_arabic"],
    "juz_name_english": ["JuzNameEnglish", "juz_name_english"],
    "surah_no": ["SurahNo", "surah_num", "surah_no"],
    "surah_name_arabic": ["SurahNameArabic", "surah_name_arabic"],
    "surah_name_english": ["SurahNameEnglish", "surah_name", "surah_name_english"],
    "surah_meaning": ["SurahMeaning", "surah_meaning"],
    "web_link": ["WebLink", "web_link", "url"],
    "classification": ["Classification", "makki_madani", "classification"],
    "ayah_no": ["AyahNo", "ayah_num", "ayah_no"],
    "english_translation": ["EnglishTranslation", "text", "english_translation", "translation"],
    "original_arabic_text": ["OrignalArabicText", "OriginalArabicText", "arabic_text", "original_arabic_text"],
    "arabic_text_plain": ["ArabicText", "arabic_text_plain"],
    "arabic_word_count": ["ArabicWordCount", "arabic_word_count"],
    "arabic_letter_count": ["ArabicLetterCount", "arabic_letter_count"],
    "audited_theme": ["AuditedTheme", "Theme", "theme", "PrimaryTheme"],
}

REQUIRED_FIELDS = [
    "surah_no",
    "surah_name_english",
    "classification",
    "ayah_no",
    "english_translation",
    "original_arabic_text",
    "juz",
]


@dataclass
class DataBundle:
    df: pd.DataFrame
    profile: Dict[str, object]
    source_path: Optional[Path]
    issues: List[Dict[str, str]]


def _first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def _resolve_columns(raw: pd.DataFrame) -> Tuple[Dict[str, str], List[str]]:
    resolved: Dict[str, str] = {}
    missing: List[str] = []
    lower_map = {str(c).strip().lower(): c for c in raw.columns}
    for canonical, aliases in COLUMN_ALIASES.items():
        match = None
        for alias in aliases:
            if alias in raw.columns:
                match = alias
                break
            if alias.lower() in lower_map:
                match = lower_map[alias.lower()]
                break
        if match is not None:
            resolved[canonical] = match
        elif canonical in REQUIRED_FIELDS:
            missing.append(canonical)
    return resolved, missing


def load_raw_dataset(path: Optional[str | Path] = None) -> Tuple[pd.DataFrame, Optional[Path]]:
    selected = Path(path) if path else _first_existing(DATASET_CANDIDATES)
    if selected is None or not selected.exists():
        raise FileNotFoundError("Dataset-Verse-by-Verse.xlsx was not found in the app data folder.")
    if selected.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(selected, sheet_name=0, engine="openpyxl")
    elif selected.suffix.lower() == ".csv":
        raw = pd.read_csv(selected)
    else:
        raise ValueError(f"Unsupported dataset format: {selected.suffix}")
    return raw, selected


def normalize_dataset(raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    resolved, missing = _resolve_columns(raw)
    issues: List[Dict[str, str]] = []
    if missing:
        for field in missing:
            issues.append({"severity": "critical", "area": "schema", "message": f"Missing required field: {field}"})
        raise ValueError("Dataset is missing required fields: " + ", ".join(missing))

    out = pd.DataFrame()
    for canonical, src in resolved.items():
        out[canonical] = raw[src]

    # Ensure optional fields exist so the UI never breaks.
    defaults = {
        "sr_no": np.arange(1, len(out) + 1),
        "juz_name_arabic": "",
        "juz_name_english": "",
        "surah_name_arabic": "",
        "surah_meaning": "",
        "web_link": "",
        "arabic_text_plain": "",
        "arabic_word_count": np.nan,
        "arabic_letter_count": np.nan,
        "audited_theme": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    numeric_cols = ["sr_no", "juz", "surah_no", "ayah_no", "arabic_word_count", "arabic_letter_count"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["surah_no"] = out["surah_no"].astype("Int64")
    out["ayah_no"] = out["ayah_no"].astype("Int64")
    out["juz"] = out["juz"].astype("Int64")

    text_cols = [
        "juz_name_arabic", "juz_name_english", "surah_name_arabic", "surah_name_english",
        "surah_meaning", "web_link", "classification", "english_translation",
        "original_arabic_text", "arabic_text_plain", "audited_theme",
    ]
    for col in text_cols:
        out[col] = out[col].fillna("").astype(str).str.strip()

    out = out.dropna(subset=["surah_no", "ayah_no", "juz", "english_translation", "original_arabic_text"])
    out = out.sort_values(["surah_no", "ayah_no"], kind="stable").reset_index(drop=True)
    out["ayah_key"] = out["surah_no"].astype(str) + ":" + out["ayah_no"].astype(str)
    out["display_ref"] = out["surah_name_english"].astype(str) + " " + out["surah_no"].astype(str) + ":" + out["ayah_no"].astype(str)
    out["classification_clean"] = out["classification"].replace({"Medani": "Madani", "Madinah": "Madani", "Makkah": "Makki"})
    out["normalized_english"] = out["english_translation"].map(normalize_english)
    out["normalized_arabic"] = out["original_arabic_text"].map(normalize_arabic)

    if out.duplicated(["surah_no", "ayah_no"]).any():
        issues.append({"severity": "critical", "area": "integrity", "message": "Duplicate Surah/Ayah references detected."})
    if out["surah_no"].nunique() != 114:
        issues.append({"severity": "high", "area": "coverage", "message": f"Expected 114 surahs, found {out['surah_no'].nunique()}."})
    if len(out) != 6236:
        issues.append({"severity": "medium", "area": "coverage", "message": f"Expected 6,236 ayahs in standard count, found {len(out):,}."})

    non_standard = sorted(set(out["classification"].dropna()) - {"Makki", "Medani", "Madani"})
    if non_standard:
        issues.append({"severity": "medium", "area": "classification", "message": "Non-standard classification values found: " + ", ".join(non_standard)})

    return out, issues


def enrich_themes(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    results = []
    for row in enriched.itertuples(index=False):
        result = tag_ayah(
            english_text=getattr(row, "english_translation"),
            arabic_text=getattr(row, "original_arabic_text"),
            surah_no=getattr(row, "surah_no"),
        )
        audited = str(getattr(row, "audited_theme", "")).strip()
        if audited:
            # Audited labels override assisted labels, but assisted fields are still kept for transparency.
            result["primary_theme"] = audited
            result["confidence"] = 1.0
            result["needs_review"] = False
            tags = [audited]
            for t in result.get("tags", []):
                if t not in tags:
                    tags.append(t)
            result["tags"] = tags[:4]
        results.append(result)

    enriched["primary_theme"] = [r["primary_theme"] for r in results]
    enriched["theme_confidence"] = [float(r["confidence"]) for r in results]
    enriched["theme_needs_review"] = [bool(r["needs_review"]) for r in results]
    enriched["theme_tags"] = [tags_to_string(r.get("tags", [])) for r in results]
    enriched["theme_scores_json"] = [scores_to_json(r.get("scores", {})) for r in results]
    enriched["theme_source"] = np.where(enriched["audited_theme"].astype(str).str.len() > 0, "audited_dataset_column", "assistive_rule_pipeline")
    return enriched


def dataset_profile(df: pd.DataFrame, issues: List[Dict[str, str]]) -> Dict[str, object]:
    theme_counts = df["primary_theme"].value_counts().to_dict() if "primary_theme" in df.columns else {}
    classification_counts = df["classification"].value_counts().to_dict()
    by_surah = (
        df.groupby(["surah_no", "surah_name_english"], dropna=False)
        .size()
        .reset_index(name="ayah_count")
        .sort_values("surah_no")
        .to_dict(orient="records")
    )
    missing_core = {col: int(df[col].isna().sum() if col in df.columns else -1) for col in REQUIRED_FIELDS}
    profile = {
        "total_ayahs": int(len(df)),
        "total_surahs": int(df["surah_no"].nunique()),
        "total_juz": int(df["juz"].nunique()),
        "duplicate_refs": int(df.duplicated(["surah_no", "ayah_no"]).sum()),
        "missing_core": missing_core,
        "classification_counts": {str(k): int(v) for k, v in classification_counts.items()},
        "theme_counts": {str(k): int(v) for k, v in theme_counts.items()},
        "review_needed": int(df.get("theme_needs_review", pd.Series([], dtype=bool)).sum()) if "theme_needs_review" in df.columns else None,
        "avg_arabic_words": float(pd.to_numeric(df.get("arabic_word_count"), errors="coerce").mean()) if "arabic_word_count" in df.columns else None,
        "avg_arabic_letters": float(pd.to_numeric(df.get("arabic_letter_count"), errors="coerce").mean()) if "arabic_letter_count" in df.columns else None,
        "issues": issues,
        "surah_index": by_surah,
        "theme_taxonomy": {
            name: {
                "description": spec.description,
                "study_use": spec.study_use,
                "caution": spec.caution,
                "icon": spec.icon,
                "color": spec.color,
            }
            for name, spec in THEME_SPECS.items()
        },
        "theme_policy": "Theme fields are assistive study/navigation tags unless an audited theme column is provided. They are not tafsir or fatwa.",
    }
    return profile


def load_data_bundle(path: Optional[str | Path] = None, enrich: bool = True) -> DataBundle:
    raw, selected = load_raw_dataset(path)
    normalized, issues = normalize_dataset(raw)
    df = enrich_themes(normalized) if enrich else normalized
    profile = dataset_profile(df, issues)
    return DataBundle(df=df, profile=profile, source_path=selected, issues=issues)


def export_processed(bundle: DataBundle, out_dir: str | Path | None = None) -> Dict[str, Path]:
    out = Path(out_dir) if out_dir else PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = out / "quran_enriched_assistive_tags.csv"
    json_path = REPORTS_DIR / "dataset_profile.json"
    bundle.df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(bundle.profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"csv": csv_path, "profile": json_path}
