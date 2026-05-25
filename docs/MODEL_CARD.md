# Model Card — AyahLab DL Theme Classifiers

## Model family

The project includes four model families:

1. MLP baseline
2. TextCNN
3. BiLSTM + Attention
4. Optional Transformer fine-tuning

## Task

Multi-class verse theme classification using English translation text and optional metadata context.

## Input

- English translation text
- optional Surah name/context

## Output

- predicted assistive theme label
- confidence/probability where available

## Training label modes

### Assistive mode

Uses transparent weak labels from the taxonomy pipeline. Suitable for lab demonstration and UI testing. Not religious authority.

### Audited mode

Uses reviewed labels from `AuditedTheme` or `Theme`. Preferred for real supervised learning.

## Metrics

The pipeline reports:

- Accuracy
- Macro-F1
- Precision/Recall/F1 per class
- training/validation curves

## Limitations

- English translation may not capture full Arabic meaning.
- Theme categories are simplified and can overlap.
- Weak labels can encode taxonomy bias.
- A high model score does not equal scholarly correctness.

## Safe deployment principles

- Show exact ayah reference.
- Preserve Quranic Arabic text.
- Show label source.
- Mark AI output as assistive.
- Prefer human-reviewed labels for final model claims.
