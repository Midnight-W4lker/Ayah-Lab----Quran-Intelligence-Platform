from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .taxonomy import normalize_arabic, normalize_english

REF_PATTERNS = [
    re.compile(r"\b(\d{1,3})\s*[:.]\s*(\d{1,3})\b"),
    re.compile(r"\bsurah\s+(\d{1,3})\s+ayah\s+(\d{1,3})\b", re.I),
]


@dataclass
class QuranSearchIndex:
    df: pd.DataFrame
    english_vectorizer: TfidfVectorizer
    english_matrix: object
    arabic_vectorizer: TfidfVectorizer
    arabic_matrix: object

    @classmethod
    def build(cls, df: pd.DataFrame) -> "QuranSearchIndex":
        english_docs = (
            df["normalized_english"].fillna("")
            + " "
            + df["surah_name_english"].fillna("").map(normalize_english)
            + " "
            + df["surah_meaning"].fillna("").map(normalize_english)
            + " "
            + df["primary_theme"].fillna("").map(normalize_english)
        )
        arabic_docs = (
            df["normalized_arabic"].fillna("")
            + " "
            + df["surah_name_arabic"].fillna("").map(normalize_arabic)
        )
        english_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)
        english_matrix = english_vectorizer.fit_transform(english_docs)
        arabic_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=30000, sublinear_tf=True)
        arabic_matrix = arabic_vectorizer.fit_transform(arabic_docs)
        return cls(df=df, english_vectorizer=english_vectorizer, english_matrix=english_matrix, arabic_vectorizer=arabic_vectorizer, arabic_matrix=arabic_matrix)

    def search(self, query: str, top_k: int = 20, theme: Optional[str] = None, surah_no: Optional[int] = None) -> pd.DataFrame:
        q = str(query or "").strip()
        if not q:
            base = self.df.copy()
            if theme and theme != "All themes":
                base = base[base["theme_tags"].str.contains(re.escape(theme), case=False, na=False)]
            if surah_no:
                base = base[base["surah_no"].astype(int) == int(surah_no)]
            return base.head(top_k).assign(search_score=0.0)

        working = self.df.copy()
        mask = pd.Series(True, index=working.index)
        if theme and theme != "All themes":
            mask &= working["theme_tags"].str.contains(re.escape(theme), case=False, na=False)
        if surah_no:
            mask &= working["surah_no"].astype(int) == int(surah_no)

        en_query = normalize_english(q)
        ar_query = normalize_arabic(q)
        en_scores = cosine_similarity(self.english_vectorizer.transform([en_query]), self.english_matrix).ravel() if en_query else np.zeros(len(working))
        ar_scores = cosine_similarity(self.arabic_vectorizer.transform([ar_query]), self.arabic_matrix).ravel() if ar_query else np.zeros(len(working))
        score = (0.68 * en_scores) + (0.32 * ar_scores)

        # Exact reference boost such as 2:255.
        for pattern in REF_PATTERNS:
            m = pattern.search(q)
            if m:
                s, a = int(m.group(1)), int(m.group(2))
                ref_mask = (working["surah_no"].astype(int) == s) & (working["ayah_no"].astype(int) == a)
                score[ref_mask.to_numpy()] += 2.0

        # Direct substring boost for exact words/phrases.
        q_en = normalize_english(q)
        q_ar = normalize_arabic(q)
        if q_en:
            score += working["normalized_english"].str.contains(re.escape(q_en), case=False, na=False).to_numpy(dtype=float) * 0.25
        if q_ar:
            score += working["normalized_arabic"].str.contains(re.escape(q_ar), case=False, na=False).to_numpy(dtype=float) * 0.25

        score = np.where(mask.to_numpy(), score, -1)
        order = np.argsort(score)[::-1]
        order = [i for i in order if score[i] >= 0]
        result = working.iloc[order[:top_k]].copy()
        result["search_score"] = score[order[:top_k]]
        return result
