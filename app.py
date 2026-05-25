from __future__ import annotations

from pathlib import Path
from html import escape
import json
import tempfile

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline import DATA_DIR, load_data_bundle, export_processed
from src.search_engine import QuranSearchIndex
from src.taxonomy import THEME_ORDER, THEME_SPECS, tag_ayah, explain_theme_result
from src.model_runtime import artifact_status, core_artifacts_ready, predict_available_models

APP_TITLE = "AyahLab"
APP_SUBTITLE = "Deep Learning Quranic AI Study Interface"

st.set_page_config(
    page_title=f"{APP_TITLE} — Quran Intelligence Platform",
    page_icon="🕌",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root {
  --green-900: #082F24;
  --green-800: #0E4737;
  --green-700: #0E5B43;
  --green-600: #1D6F55;
  --gold-600: #B99047;
  --gold-200: #EFE1BD;
  --cream-50: #FFFDF8;
  --cream-100: #F8F4EA;
  --ink: #18251F;
  --muted: #68756E;
  --line: rgba(14, 91, 67, 0.14);
  --danger: #8E3B2D;
}
html, body, [class*="css"] { color: var(--ink); }
.block-container { padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1380px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #082F24 0%, #0E4737 54%, #0B3026 100%); }
[data-testid="stSidebar"] * { color: #F9F4E6 !important; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label { border-radius: 12px; padding: 0.25rem 0.45rem; }
.main-hero {
  border: 1px solid var(--line);
  background: radial-gradient(circle at top right, rgba(185,144,71,.17), transparent 30%), linear-gradient(135deg, #FFFDF8 0%, #F8F4EA 55%, #EEF4EF 100%);
  border-radius: 28px;
  padding: 1.6rem 1.7rem;
  box-shadow: 0 18px 50px rgba(8,47,36,.08);
  margin-bottom: 1.1rem;
}
.eyebrow { color: var(--gold-600); font-weight: 800; letter-spacing: .09em; text-transform: uppercase; font-size: .72rem; }
.hero-title { font-size: clamp(2.0rem, 4vw, 4.0rem); line-height: .98; font-weight: 900; color: var(--green-900); margin: .35rem 0 .65rem; }
.hero-copy { font-size: 1.02rem; color: var(--muted); max-width: 880px; line-height: 1.65; }
.safe-note {
  border: 1px solid rgba(185, 144, 71, .35);
  background: rgba(255, 249, 232, .78);
  border-radius: 18px;
  padding: .85rem 1rem;
  color: #4F3C18;
  margin-top: .9rem;
  line-height: 1.55;
}
.metric-card, .glass-card, .ayah-card {
  background: rgba(255,253,248,.94);
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 1rem;
  box-shadow: 0 12px 35px rgba(8,47,36,.06);
}
.metric-label { color: var(--muted); font-size: .78rem; font-weight: 800; text-transform: uppercase; letter-spacing: .06em; }
.metric-value { font-size: 1.8rem; font-weight: 900; color: var(--green-900); }
.metric-help { color: var(--muted); font-size: .85rem; }
.section-title { font-weight: 900; color: var(--green-900); margin: .2rem 0 .35rem; }
.section-copy { color: var(--muted); line-height: 1.55; }
.ayah-card { margin-bottom: .85rem; }
.ayah-meta { display:flex; flex-wrap:wrap; gap:.35rem; margin-bottom: .8rem; }
.chip {
  display:inline-flex; align-items:center; gap:.25rem;
  border: 1px solid rgba(14,91,67,.18);
  background: #F5F1E7;
  color: #244037;
  border-radius: 999px;
  padding: .22rem .6rem;
  font-size: .77rem;
  font-weight: 700;
}
.chip-gold { background: #FFF5D7; border-color: rgba(185,144,71,.32); color: #5E4617; }
.chip-warn { background: #FFF0EA; border-color: rgba(142,59,45,.28); color: #7C3529; }
.arabic-text {
  direction: rtl;
  text-align: right;
  font-family: 'Amiri', 'Scheherazade New', 'Noto Naskh Arabic', serif;
  font-size: clamp(1.55rem, 2.1vw, 2.2rem);
  line-height: 2.15;
  color: #101C17;
  margin: .4rem 0 .85rem;
}
.translation { color:#34463E; line-height:1.65; font-size: 1.02rem; }
.ref-title { font-weight: 900; color: var(--green-900); font-size: 1rem; }
.small-muted { color: var(--muted); font-size: .83rem; }
.pipeline-step {
  border-left: 4px solid var(--gold-600);
  background: rgba(255,253,248,.95);
  border-radius: 16px;
  padding: .9rem 1rem;
  min-height: 116px;
}
.status-ok { color:#0E5B43; font-weight: 800; }
.status-warn { color:#8E3B2D; font-weight: 800; }
hr { border: none; height: 1px; background: var(--line); margin: 1.2rem 0; }
a { color: var(--green-700) !important; text-decoration: none; font-weight: 700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(text: object) -> str:
    return escape(str(text or ""))


def safe_dataframe(data, **kwargs):
    """Render Streamlit dataframes without PyArrow mixed-type warnings.

    Streamlit sends dataframes through Arrow. Columns that mix numbers with
    placeholders like em-dashes can trigger noisy conversion warnings, so this
    helper normalizes only mixed object columns for display.
    """
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    frame = frame.copy()
    for col in frame.columns:
        if frame[col].dtype == "object":
            non_null = frame[col].dropna()
            if len(non_null):
                type_names = {type(x).__name__ for x in non_null}
                # Only coerce columns that contain mixed Python types.
                # Pure string columns and pure numeric columns remain untouched.
                if len(type_names) > 1:
                    frame[col] = frame[col].astype(str)
    return st.dataframe(frame, **kwargs)


@st.cache_data(show_spinner=False)
def load_default_bundle() -> tuple[pd.DataFrame, dict, list, str]:
    bundle = load_data_bundle()
    return bundle.df, bundle.profile, bundle.issues, str(bundle.source_path or "")


@st.cache_resource(show_spinner=False)
def build_search_index(df: pd.DataFrame) -> QuranSearchIndex:
    return QuranSearchIndex.build(df)


def metric_card(label: str, value: str, help_text: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{html(label)}</div>
          <div class="metric-value">{html(value)}</div>
          <div class="metric-help">{html(help_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def theme_chip(theme: str, warn: bool = False) -> str:
    spec = THEME_SPECS.get(theme)
    icon = spec.icon if spec else "✨"
    klass = "chip chip-warn" if warn else "chip"
    return f'<span class="{klass}">{html(icon)} {html(theme)}</span>'


def render_ayah_card(row: pd.Series, show_scores: bool = False):
    tags = [t.strip() for t in str(row.get("theme_tags", "")).split("|") if t.strip()]
    chips = [f'<span class="chip chip-gold">{html(row.get("classification", ""))}</span>']
    chips.append(f'<span class="chip">Juz {int(row.get("juz", 0))}</span>')
    chips.append(f'<span class="chip">{html(row.get("ayah_key", ""))}</span>')
    for t in tags[:4]:
        chips.append(theme_chip(t, warn=bool(row.get("theme_needs_review", False)) and t == row.get("primary_theme")))
    confidence = float(row.get("theme_confidence", 0.0) or 0.0)
    review_label = " · review recommended" if bool(row.get("theme_needs_review", False)) else ""
    link = str(row.get("web_link", "") or "").strip()
    link_html = f' · <a href="{html(link)}" target="_blank" rel="noopener">Open source link</a>' if link else ""
    score_html = ""
    if show_scores:
        try:
            scores = json.loads(row.get("theme_scores_json", "{}"))
            bits = []
            for name, data in scores.items():
                hits = data.get("english_hits", []) + data.get("arabic_hits", [])
                hit_text = ", ".join([str(h) for h in hits[:4]]) if hits else "surah/context boost"
                bits.append(f"<div class='small-muted'><b>{html(name)}</b>: score {data.get('score', 0)} · hits: {html(hit_text)}</div>")
            score_html = "".join(bits)
        except Exception:
            score_html = ""
    st.markdown(
        f"""
        <div class="ayah-card">
          <div class="ref-title">{html(row.get("display_ref", ""))}</div>
          <div class="small-muted">{html(row.get("surah_name_arabic", ""))} · {html(row.get("surah_meaning", ""))}{link_html}</div>
          <div class="ayah-meta">{''.join(chips)}</div>
          <div class="arabic-text">{html(row.get("original_arabic_text", ""))}</div>
          <div class="translation">{html(row.get("english_translation", ""))}</div>
          <hr />
          <div class="small-muted">Theme source: {html(row.get("theme_source", ""))} · confidence {confidence:.0%}{html(review_label)}</div>
          {score_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def theme_distribution_fig(df: pd.DataFrame):
    counts = df["primary_theme"].value_counts().reindex([t for t in THEME_ORDER if t in df["primary_theme"].unique()]).dropna().reset_index()
    counts.columns = ["Theme", "Ayahs"]
    colors = [THEME_SPECS[t].color if t in THEME_SPECS else "#777" for t in counts["Theme"]]
    fig = px.bar(counts, x="Theme", y="Ayahs", text="Ayahs", title="Assistive Theme Distribution")
    fig.update_traces(marker_color=colors, textposition="outside")
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=50, b=80), xaxis_tickangle=-30, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def hero():
    st.markdown(
        """
        <div class="main-hero">
          <div class="eyebrow">Quran-respectful AI interface</div>
          <div class="hero-title">AyahLab DL Quran Intelligence Platform</div>
          <div class="hero-copy">
            A professional UI for exploring the complete verse-by-verse Quran dataset, searching ayahs, reviewing Makki/Madani metadata, and using transparent AI-assisted theme tags without altering the Quranic text.
          </div>
          <div class="safe-note">
            <b>Respect boundary:</b> The Arabic text is displayed exactly from the dataset. Theme labels are study/navigation aids, not tafsir, fatwa, or a replacement for qualified scholarship. Low-confidence ayahs are marked for review.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_overview(df: pd.DataFrame, profile: dict, source_path: str):
    hero()
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Ayahs", f"{profile['total_ayahs']:,}", "complete verse records")
    with c2: metric_card("Surahs", f"{profile['total_surahs']}", "expected: 114")
    with c3: metric_card("Juz", f"{profile['total_juz']}", "expected: 30")
    with c4: metric_card("Review Flags", f"{profile.get('review_needed', 0):,}", "low-confidence theme tags")

    st.markdown("### Professional pipeline design")
    p1, p2, p3, p4, p5 = st.columns(5)
    steps = [
        ("1", "Ingest", "Read Excel/CSV, resolve column aliases, preserve Arabic exactly."),
        ("2", "Validate", "Check 6,236 ayahs, 114 surahs, duplicate references, missing core fields."),
        ("3", "Enrich", "Add normalized search fields and conservative multi-label theme tags."),
        ("4", "Retrieve", "Build English + Arabic hybrid TF-IDF search with verse-reference boost."),
        ("5", "Review", "Expose confidence, keyword hits, source links, and audit-ready exports."),
    ]
    for col, (num, title, copy) in zip([p1, p2, p3, p4, p5], steps):
        with col:
            st.markdown(f"<div class='pipeline-step'><b>{num}. {html(title)}</b><br><span class='small-muted'>{html(copy)}</span></div>", unsafe_allow_html=True)

    st.plotly_chart(theme_distribution_fig(df), use_container_width=True)

    st.markdown("### Dataset status")
    st.write(f"Loaded from: `{source_path}`")
    if profile.get("issues"):
        for issue in profile["issues"]:
            st.warning(f"{issue['severity'].upper()} · {issue['area']}: {issue['message']}")
    else:
        st.success("Core dataset integrity checks passed.")

    with st.expander("Makki/Madani classification distribution"):
        dist = pd.DataFrame(list(profile["classification_counts"].items()), columns=["Classification", "Ayahs"])
        safe_dataframe(dist, hide_index=True, use_container_width=True)


def page_explorer(df: pd.DataFrame):
    st.markdown("## Quran Explorer")
    st.caption("Filter by surah, juz, classification, and assistive theme. Arabic text is displayed from the dataset without rewriting.")
    left, right = st.columns([0.32, 0.68], gap="large")
    with left:
        st.markdown("#### Filters")
        surah_options = ["All surahs"] + [f"{int(r.surah_no)} — {r.surah_name_english}" for r in df.drop_duplicates("surah_no").itertuples()]
        surah_pick = st.selectbox("Surah", surah_options)
        juz_options = ["All juz"] + [str(int(x)) for x in sorted(df["juz"].dropna().unique())]
        juz_pick = st.selectbox("Juz", juz_options)
        class_options = ["All classifications"] + sorted(df["classification"].dropna().unique().tolist())
        class_pick = st.selectbox("Classification", class_options)
        theme_pick = st.selectbox("Assistive theme", ["All themes"] + list(THEME_ORDER))
        review_filter = st.radio("Review status", ["All", "Review needed", "Confident only"], horizontal=False)
        q = st.text_input("Search inside filtered results", placeholder="e.g. mercy, 2:255, الرحمن")
        limit = st.slider("Results shown", 5, 80, 20, step=5)

    filtered = df.copy()
    if surah_pick != "All surahs":
        filtered = filtered[filtered["surah_no"].astype(int) == int(surah_pick.split("—")[0].strip())]
    if juz_pick != "All juz":
        filtered = filtered[filtered["juz"].astype(int) == int(juz_pick)]
    if class_pick != "All classifications":
        filtered = filtered[filtered["classification"] == class_pick]
    if theme_pick != "All themes":
        filtered = filtered[filtered["theme_tags"].str.contains(theme_pick, regex=False, na=False)]
    if review_filter == "Review needed":
        filtered = filtered[filtered["theme_needs_review"]]
    elif review_filter == "Confident only":
        filtered = filtered[~filtered["theme_needs_review"]]

    if q.strip():
        temp_index = QuranSearchIndex.build(filtered if len(filtered) else df)
        filtered = temp_index.search(q, top_k=limit)
    else:
        filtered = filtered.head(limit)

    with right:
        st.markdown(f"#### Showing {len(filtered):,} ayah cards")
        if filtered.empty:
            st.info("No ayahs matched the current filters.")
        show_scores = st.toggle("Show theme scoring traces", value=False)
        for _, row in filtered.iterrows():
            render_ayah_card(row, show_scores=show_scores)


def page_search(df: pd.DataFrame):
    st.markdown("## Search & Study")
    st.caption("Hybrid retrieval: English translation TF-IDF + Arabic character matching + direct verse reference boost.")
    index = build_search_index(df)
    c1, c2, c3 = st.columns([0.55, 0.25, 0.2])
    with c1:
        query = st.text_input("Search Quran dataset", placeholder="Try: patience, 2:255, ربنا, inheritance")
    with c2:
        theme = st.selectbox("Theme scope", ["All themes"] + list(THEME_ORDER))
    with c3:
        top_k = st.number_input("Top results", min_value=3, max_value=50, value=12, step=1)

    if query.strip():
        results = index.search(query, top_k=int(top_k), theme=theme)
        st.markdown(f"#### Results for `{query}`")
        if results.empty:
            st.info("No relevant result found.")
        for _, row in results.iterrows():
            render_ayah_card(row, show_scores=False)
    else:
        st.info("Enter a word, phrase, Arabic term, surah name, or reference like 2:255.")

    with st.expander("Why this search design?"):
        st.markdown(
            """
            - English translation and metadata are indexed with word/phrase TF-IDF.
            - Arabic text is indexed separately with character n-grams, which is more tolerant of morphology and spacing.
            - References such as `2:255` receive a strong exact-match boost.
            - The search system retrieves ayahs; it does not answer religious rulings by itself.
            """
        )


def page_classifier():
    st.markdown("## Theme Classifier Studio")
    st.caption("This studio uses the transparent assistive taxonomy. If you later add scholar-audited theme labels, the app can expose them as the authoritative theme source.")
    text = st.text_area("Paste an English translation or short ayah text", height=145, placeholder="Paste ayah translation here...")
    arabic = st.text_area("Optional Arabic text", height=95, placeholder="Arabic text is optional for analysis...")
    surah_no = st.number_input("Optional Surah number for context boost", min_value=0, max_value=114, value=0, step=1)

    if st.button("Analyze theme", type="primary"):
        if not text.strip() and not arabic.strip():
            st.warning("Please paste English or Arabic text first.")
        else:
            result = tag_ayah(text, arabic, surah_no if surah_no else None)
            st.markdown("### Result")
            primary = result["primary_theme"]
            spec = THEME_SPECS.get(primary)
            st.markdown(
                f"""
                <div class="glass-card">
                  <div class="metric-label">Primary assistive theme</div>
                  <div class="metric-value">{html(spec.icon if spec else '✨')} {html(primary)}</div>
                  <div class="section-copy">{html(explain_theme_result(result))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### Top scoring traces")
            rows = []
            for name, data in result.get("scores", {}).items():
                hits = data.get("english_hits", []) + data.get("arabic_hits", [])
                rows.append({
                    "Theme": name,
                    "Score": data.get("score", 0),
                    "Hits": ", ".join(map(str, hits[:8])) or "context/none",
                    "Surah boost": data.get("surah_boost", 0),
                })
            safe_dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.warning("This is not tafsir. Use it as a discovery and review aid only.")

            st.markdown("### Local deep learning model predictions")
            if core_artifacts_ready() and text.strip():
                try:
                    dl_outputs = predict_available_models(text, top_k=3)
                    rows = []
                    for output in dl_outputs:
                        for rank, pred in enumerate(output["top_predictions"], start=1):
                            rows.append({
                                "Model": output["model"],
                                "Rank": rank,
                                "Predicted assistive theme": pred["theme"],
                                "Confidence": round(pred["confidence"], 4),
                            })
                    if rows:
                        safe_dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                        st.caption("The local MLP/TextCNN checkpoints are trained on assistive rule labels for DL lab demonstration, not scholar-reviewed tafsir labels.")
                    else:
                        st.info("No local model prediction was produced for this input.")
                except Exception as exc:
                    st.warning(f"Local DL model inference could not run: {exc}")
            else:
                st.info("Train or generate the local model artifacts to enable MLP/TextCNN predictions in this section.")


def page_theme_atlas(df: pd.DataFrame):
    st.markdown("## Theme Atlas")
    st.caption("Each theme is intentionally designed with a description, intended use, and caution because Quranic classification must be handled with adab and traceability.")
    theme = st.selectbox("Select theme", list(THEME_ORDER), index=0)
    spec = THEME_SPECS[theme]
    subset = df[df["theme_tags"].str.contains(theme, regex=False, na=False)].copy()
    c1, c2, c3 = st.columns([0.44, 0.28, 0.28])
    with c1:
        st.markdown(
            f"""
            <div class="glass-card">
              <div class="eyebrow">{html(spec.icon)} Theme</div>
              <h2 class="section-title">{html(spec.name)}</h2>
              <p class="section-copy">{html(spec.description)}</p>
              <hr />
              <b>Use:</b> <span class="section-copy">{html(spec.study_use)}</span><br>
              <b>Caution:</b> <span class="section-copy">{html(spec.caution)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        metric_card("Tagged ayahs", f"{len(subset):,}", "includes primary + secondary tags")
    with c3:
        primary_count = int((df["primary_theme"] == theme).sum())
        metric_card("Primary ayahs", f"{primary_count:,}", "highest-ranked tag")

    if not subset.empty:
        by_class = subset["classification"].value_counts().reset_index()
        by_class.columns = ["Classification", "Ayahs"]
        fig = px.pie(by_class, names="Classification", values="Ayahs", title=f"{theme}: Makki/Madani distribution")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Strong examples for review")
        examples = subset.sort_values(["theme_confidence", "surah_no", "ayah_no"], ascending=[False, True, True]).head(8)
        show_scores = st.toggle("Show scoring traces for examples", value=True)
        for _, row in examples.iterrows():
            render_ayah_card(row, show_scores=show_scores)
    else:
        st.info("No ayahs were tagged with this theme by the assistive pipeline.")


def page_pipeline(df: pd.DataFrame, profile: dict, issues: list):
    st.markdown("## Pipeline & Data QA")
    st.caption("A production-grade Quranic app must prioritize data integrity, traceability, and review over impressive-looking predictions.")

    checks = [
        ("6,236 ayahs present", profile["total_ayahs"] == 6236, f"Found {profile['total_ayahs']:,}"),
        ("114 surahs present", profile["total_surahs"] == 114, f"Found {profile['total_surahs']:,}"),
        ("30 juz present", profile["total_juz"] == 30, f"Found {profile['total_juz']:,}"),
        ("No duplicate references", profile["duplicate_refs"] == 0, f"Duplicates: {profile['duplicate_refs']:,}"),
        ("Core fields non-null", all(v == 0 for v in profile["missing_core"].values()), str(profile["missing_core"])),
        ("Theme source is traceable", "theme_source" in df.columns, "audited or assistive source shown per ayah"),
    ]
    st.markdown("### Integrity checklist")
    qa = pd.DataFrame([{"Check": c, "Status": "PASS" if ok else "REVIEW", "Details": d} for c, ok, d in checks])
    safe_dataframe(qa, hide_index=True, use_container_width=True)

    if issues:
        st.markdown("### Issues flagged")
        safe_dataframe(pd.DataFrame(issues), hide_index=True, use_container_width=True)
    else:
        st.success("No critical issues were flagged by the app pipeline.")

    st.markdown("### Surah coverage")
    surah_df = pd.DataFrame(profile["surah_index"])
    safe_dataframe(surah_df, hide_index=True, use_container_width=True, height=320)

    st.markdown("### Export review data")
    st.write("Use this export for human audit, theme correction, and model training after review.")
    export_cols = [
        "ayah_key", "surah_no", "ayah_no", "surah_name_english", "surah_name_arabic",
        "classification", "juz", "original_arabic_text", "english_translation", "primary_theme",
        "theme_confidence", "theme_needs_review", "theme_tags", "theme_source", "web_link",
    ]
    csv = df[export_cols].to_csv(index=False, encoding="utf-8-sig")
    st.download_button("Download enriched CSV", data=csv, file_name="quran_enriched_assistive_tags.csv", mime="text/csv")




def _load_json_report(filename: str) -> dict:
    report_path = Path(__file__).resolve().parent / "reports" / filename
    if report_path.exists():
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _load_dl_report() -> dict:
    return _load_json_report("dl_training_report.json")


def _load_transformer_report() -> dict:
    return _load_json_report("transformer_training_report.json")


def _bert_checkpoint_ready() -> bool:
    bert_dir = Path(__file__).resolve().parent / "models" / "bert_model"
    if not bert_dir.exists():
        return False
    has_config = (bert_dir / "config.json").exists()
    has_weights = any((bert_dir / name).exists() for name in ["model.safetensors", "pytorch_model.bin", "tf_model.h5"])
    has_tokenizer = any((bert_dir / name).exists() for name in ["tokenizer.json", "vocab.txt", "spiece.model"])
    return bool(has_config and has_weights and has_tokenizer)


def page_dl_final_project(df: pd.DataFrame):
    st.markdown("## Deep Learning Final Project")
    st.caption("A GitHub-ready DL lab project built on the same AyahLab Quran dataset and UI, with careful label governance.")

    st.markdown(
        """
        <div class="safe-note">
        <b>Academic positioning:</b> This project applies deep learning to Quranic verse-theme navigation using English translations and metadata. 
        It does not claim to infer the final meaning of the Quran. Theme outputs are assistive unless trained on reviewed labels.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Dataset", f"{len(df):,}", "ayah records")
    with c2: metric_card("DL models", "4", "MLP, CNN, BiLSTM, Transformer")
    with c3: metric_card("Theme mode", "Assistive", "audit before religious use")
    with c4: metric_card("Deployment", "Streamlit", "GitHub/LinkedIn ready")

    st.markdown("### Autonomous DL pipeline")
    steps = [
        ("01", "Data ingestion", "Load Excel, validate 6,236 ayahs, preserve exact Arabic, normalize only model input text."),
        ("02", "Theme governance", "Use audited labels when available; otherwise use weak assistive tags for lab demonstration only."),
        ("03", "Preprocessing", "Clean English translation text, encode labels, stratified train/validation/test split."),
        ("04", "Model training", "Train TF-IDF MLP, TextCNN, BiLSTM+Attention, and optional Transformer fine-tuning."),
        ("05", "Evaluation", "Track accuracy, macro-F1, classification report, confusion patterns, and low-confidence cases."),
        ("06", "Deployment", "Serve Quran Explorer, Search, Theme Atlas, Classifier Studio, and DL Model Lab in Streamlit."),
    ]
    cols = st.columns(3)
    for i, (num, title, copy) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(f"<div class='pipeline-step'><b>{num}. {html(title)}</b><br><span class='small-muted'>{html(copy)}</span></div>", unsafe_allow_html=True)

    st.markdown("### Deep learning concepts covered")
    concepts = pd.DataFrame([
        {"Model": "MLP baseline", "Architecture": "TF-IDF → Dense layers", "DL concepts": "Activation functions, BatchNorm, Dropout, CrossEntropyLoss, AdamW, early stopping", "Purpose": "Fast neural baseline"},
        {"Model": "TextCNN", "Architecture": "Embedding → Conv1D kernels → GlobalMaxPool", "DL concepts": "Embeddings, convolution, pooling, n-gram feature extraction", "Purpose": "Capture short phrase patterns"},
        {"Model": "BiLSTM + Attention", "Architecture": "Embedding → BiLSTM → attention pooling", "DL concepts": "Sequence modeling, bidirectionality, attention weights", "Purpose": "Capture verse-level context order"},
        {"Model": "Transformer optional", "Architecture": "DistilBERT/BERT classification head", "DL concepts": "Transfer learning, contextual embeddings, fine-tuning", "Purpose": "Strongest optional model"},
    ])
    safe_dataframe(concepts, hide_index=True, use_container_width=True)

    report = _load_dl_report()
    transformer_report = _load_transformer_report()
    st.markdown("### Training report status")
    if report or transformer_report:
        label_mode = report.get("label_mode") or transformer_report.get("label_mode", "unknown")
        st.success(f"Training report found. Label mode: {label_mode}")
        rows = []
        for name, item in report.get("models", {}).items():
            if name.lower() in {"bert_model", "bert", "transformer"}:
                # The Transformer is reported separately by train_transformer_optional.py.
                # Avoid displaying stale placeholder rows from older quick-training reports.
                continue
            rows.append({
                "Model": name.upper(),
                "Architecture": item.get("architecture", ""),
                "Parameters": item.get("parameters", None),
                "Accuracy": round(float(item.get("accuracy", 0)), 4),
                "Macro-F1": round(float(item.get("macro_f1", 0)), 4),
            })

        if transformer_report:
            rows.append({
                "Model": "BERT / TRANSFORMER",
                "Architecture": transformer_report.get("model_name", "Transformer sequence classification checkpoint"),
                "Parameters": "~67M" if "distilbert" in transformer_report.get("model_name", "").lower() else "checkpoint",
                "Accuracy": round(float(transformer_report.get("accuracy", 0)), 4),
                "Macro-F1": round(float(transformer_report.get("macro_f1", 0)), 4),
            })
        elif _bert_checkpoint_ready():
            rows.append({
                "Model": "BERT / TRANSFORMER",
                "Architecture": "Local Transformer checkpoint detected",
                "Parameters": "checkpoint",
                "Accuracy": "metrics file missing",
                "Macro-F1": "metrics file missing",
            })

        if rows:
            safe_dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(report.get("quran_respect_policy") or transformer_report.get("quran_respect_policy", ""))
    else:
        st.info("No local DL training report yet. Run the training command below to generate reports/dl_training_report.json.")
        st.code("python scripts/train_deep_learning_models.py --label-mode assistive --quick --epochs 5", language="bash")
        st.code("python scripts/train_deep_learning_models.py --label-mode audited --epochs 12", language="bash")

    st.markdown("### Final submission assets")
    st.markdown(
        """
        The project package includes:
        - Streamlit production UI
        - real Quran dataset in `data/`
        - PyTorch DL training scripts
        - optional Transformer fine-tuning script
        - GitHub README, dataset card, model card, ethics policy
        - LinkedIn post draft and upload checklist
        - notebook version for lab marking
        """
    )


def page_model_lab(df: pd.DataFrame):
    st.markdown("## Model Lab")
    st.caption("This section is deliberately strict: deep learning should be trained on verified labels, not on weak tags presented as religious truth.")

    audited_present = df["audited_theme"].astype(str).str.strip().ne("").any()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Current label state")
        if audited_present:
            st.success("An audited theme column was detected. You can train a supervised classifier from reviewed labels.")
        else:
            st.warning("No audited theme column detected. Current theme tags are assistive weak labels only.")
        st.markdown(
            """
            Recommended label hierarchy:
            1. Exact Quran dataset fields: Surah, ayah, Arabic, translation, Juz, Makki/Madani.
            2. Human-reviewed theme labels: acceptable for supervised training.
            3. Assistive rule tags: acceptable for search/filtering and audit queues, not final truth.
            """
        )
    with c2:
        st.markdown("### Production model roadmap")
        st.markdown(
            """
            - Add `AuditedTheme` or `Theme` column after scholarly/teacher review.
            - Train baseline TF-IDF Logistic Regression for reliable quick comparison.
            - Fine-tune multilingual/Arabic-aware transformer only after label quality is stable.
            - Track macro-F1, per-theme confusion, low-confidence samples, and data version.
            - Keep model output explainable and always show the exact ayah source.
            """
        )

    st.markdown("### Local deep learning runtime artifacts")
    safe_dataframe(pd.DataFrame(artifact_status()), hide_index=True, use_container_width=True)
    if core_artifacts_ready():
        st.success("Core MLP/TextCNN artifacts are present and ready for local inference.")
    else:
        st.warning("Core artifacts are missing. Run `python scripts/generate_model_artifacts.py` or `python scripts/train_deep_learning_models.py --label-mode assistive --quick`.")


def sidebar():
    st.sidebar.markdown(f"# 🕌 {APP_TITLE}")
    st.sidebar.caption(APP_SUBTITLE)
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Quran Explorer", "Search & Study", "Theme Atlas", "Classifier Studio", "Deep Learning Final", "Pipeline & QA", "Model Lab"],
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Design principle**")
    st.sidebar.caption("Preserve Quranic text, expose uncertainty, and make every AI-derived label traceable.")
    return page


def main():
    try:
        df, profile, issues, source_path = load_default_bundle()
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.info("Place Dataset-Verse-by-Verse.xlsx inside the data/ folder and restart the app.")
        return

    page = sidebar()
    if page == "Overview":
        page_overview(df, profile, source_path)
    elif page == "Quran Explorer":
        page_explorer(df)
    elif page == "Search & Study":
        page_search(df)
    elif page == "Theme Atlas":
        page_theme_atlas(df)
    elif page == "Classifier Studio":
        page_classifier()
    elif page == "Deep Learning Final":
        page_dl_final_project(df)
    elif page == "Pipeline & QA":
        page_pipeline(df, profile, issues)
    elif page == "Model Lab":
        page_model_lab(df)


if __name__ == "__main__":
    main()
