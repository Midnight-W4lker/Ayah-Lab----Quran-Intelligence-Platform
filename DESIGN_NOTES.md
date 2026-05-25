# Design Notes — Quran-respectful AI Architecture

## Why the app does not treat generated themes as final truth

The uploaded dataset has excellent structural coverage for the Quran: verse references, Arabic text, translation, Surah metadata, Juz, and classification. However, it does not contain verified verse-level theme labels. A production-quality Quran app should never hide that distinction.

The app therefore uses assisted theme tags only for navigation and review. The UI labels this clearly and marks uncertain cases.

## Autonomous pipeline

```text
Excel/CSV Quran data
  -> schema alias resolver
  -> strict validation
  -> canonical ayah table
  -> exact Arabic display fields preserved
  -> normalized search fields generated separately
  -> transparent theme scoring
  -> review flags
  -> hybrid search index
  -> UI + audit export
```

## Theme handling rules

1. Preserve text exactly.
2. Show source reference for every ayah.
3. Expose theme confidence and scoring traces.
4. Mark low-confidence ayahs for review.
5. Use multi-label tags because one ayah can carry multiple meanings.
6. Separate legal/conflict themes into explicit careful categories so they are not decontextualized.
7. Never present AI output as tafsir or fatwa.

## Recommended additions for final deployment

- Add reviewed tafsir/source references if you plan to explain ayahs.
- Add translation source metadata.
- Add per-theme review workflow.
- Add login/roles if scholars/teachers will audit labels.
- Add model/version registry if you train classifiers.
- Add a changelog for every dataset/theme modification.

