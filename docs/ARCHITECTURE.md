# System Architecture

```mermaid
flowchart LR
    A[Dataset-Verse-by-Verse.xlsx] --> B[Data Pipeline]
    B --> C[Schema Validation]
    C --> D[Normalized Search Fields]
    C --> E[Exact Quran Text Display]
    D --> F[Assistive Theme Taxonomy]
    F --> G[Review Flags + Confidence]
    G --> H[Training Dataset]
    H --> I1[MLP]
    H --> I2[TextCNN]
    H --> I3[BiLSTM + Attention]
    H --> I4[Optional Transformer]
    I1 --> J[Evaluation Report]
    I2 --> J
    I3 --> J
    I4 --> J
    J --> K[Streamlit Model Lab]
    E --> L[Quran Explorer]
    D --> M[Hybrid Search]
    F --> N[Theme Atlas]
```

## Design priorities

1. Preserve Quranic Arabic text exactly.
2. Keep label source visible.
3. Separate facts, assistive labels, and audited labels.
4. Make the UI useful even before heavy model training.
5. Keep training scripts modular and reproducible.
