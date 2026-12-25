# Domain-specific error analysis and model disk footprint (2026-12-25)

This supplements [the frozen test comparison](comparison-2026-12-25.md). No model was retrained, tuned, or rerun here. The 1,115 official test IDs and exact labels were checked against both saved CSVs. Results are **descriptive**; crop-level correlations, absence of writer IDs and the lack of clinical field annotations prevent generalization to prescription-level clinical safety.

## 1. Character-level taxonomy

NFC normalization and collapsed/trimmed whitespace match the primary scoring method; case, digits and punctuation remain meaningful. Minimum Levenshtein alignment uses a fixed diagonal (match/substitution), deletion, insertion tie order. Different optimal alignments can assign individual edit types differently; totals must equal the original CER numerator.

| Category | TrOCR | PaddleOCR |
|---|---:|---:|
| Reference characters | 7,325 | 7,325 |
| Substitutions | 2,751 | 2,218 |
| Insertions | 2,652 | 102 |
| Deletions | 114 | 1,849 |
| Total character edits | 5,517 | 4,169 |
| Mismatched crops | 1,027/1,115 | 1,009/1,115 |
| Crops with at least one inserted space | 577 | 4 |
| Crops with at least one deleted space | 10 | 63 |
| Crops with more output tokens than reference | 725 | 28 |
| Crops with fewer output tokens than reference | 23 | 84 |

TrOCR exhibits substantially more extra characters and longer output token sequences, whereas PaddleOCR exhibits more missing characters and shorter token sequences. Inserted/deleted whitespace and token counts are proxies for splitting/merging, **not** verified individual word-boundary errors. Character substitutions including punctuation and whitespace are also possible. Among the proposal's examples of similar-looking characters, TrOCR made 11 lowercase l→1, 10 o→0, 15 u→n and 15 c→e substitutions; PaddleOCR made 7, 6, 4 and 13 respectively. These are directional counts for the exact characters (the JSON lists case variants and reverse directions too).

## 2. Prescription-domain observations

The official label file has only image ID and transcription text. It does not identify medicine-name, dose, strength, or unit fields. Therefore no medicine-name-specific clinical accuracy rate is claimed. Illustrative source-label transcription errors (not medical advice or validated drug identities):

| Crop | Reference text | TrOCR output | PaddleOCR output |
|---|---|---|---|
| P0001.jpg | Nexcital | Nexcitae | Nixcikl |
| P0002.jpg | Inderen | indexers . | Indereon. |
| P0017.jpg | Traxy 500 | Treasury 1,1500s | Bhar ) |
| P0068.jpg | Rudi 120 | profend set | Aed |
| P0070.jpg | Indever 10 | 6 Cesselnut | 3 |

Numeric text was evaluated as exact ordered lists of ASCII digit strings, retaining decimal/comma separators within the matched strings.

| Category | TrOCR | PaddleOCR |
|---|---:|---:|
| Reference crops containing a numeric string | 48 | 48 |
| Exact numeric string list | 22/48 (45.8%) | 5/48 (10.4%) |
| Incorrect numeric string list | 26/48 (54.2%) | 43/48 (89.6%) |
| Reference crops with decimal/comma between digits | 0 | 0 |
| Reference crops with common unit tokens (mg, ml, mcg, g, kg, IU, μg/µg) | 0 | 0 |

These small overlapping descriptive subsets are not a new hypothesis test. Numeric string fidelity cannot be interpreted as dose or strength correctness. Decimal and unit error rates are not estimable from this test split. No dose/medicine corrections or lexicon-based postprocessing were applied.

## 3. Model disk size (publisher file metadata)

The pinned public repositories list the serialized weight files that correspond to the actual loaders. Compare weight-file sizes only, not entire repositories (TrOCR also publishes duplicate PyTorch-format weights).

| Frozen model | Weight file | Published approximate disk size |
|---|---|---:|
| [microsoft/trocr-base-handwritten, eaacaf4](https://huggingface.co/microsoft/trocr-base-handwritten/tree/eaacaf452b06415df8f10bb6fad3a4c11e609406) | model.safetensors | 1.33 GB |
| [PaddlePaddle/en_PP-OCRv5_mobile_rec, 267c36e](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec/tree/267c36e24c331595590fe7bd72bde2436fd286f2) | inference.pdiparams | 7.77 MB |

Thus the TrOCR serialized weight file is approximately 171 times larger (decimal GB/MB, rounded metadata). This is storage footprint, not measured resident RAM or a parameter-count ratio. Model graph/config/tokenizer files, framework dependencies and cached duplicates are excluded. PaddleOCR's separate graph is about 218 kB. The Paddle weight SHA-256 in the publisher file page matches the archived run metadata.

## 4. Peak CPU process memory: pending measurement

The two original run metadata files record CPU/thread/backend and latency, but **not** peak process RSS. The proposal asks for peak process memory only if comparably measurable. Do not estimate RAM from weight bytes or claim the memory part of the hypothesis has been established. For a matched follow-up, use the exact pinned checkpoints and original preprocessing, CPU and batch size 1, the same pinned package versions, separate fresh Linux processes in a common Kaggle CPU environment, two configured inference threads, and the same fixed ordered training-only crop list (e.g. first 30 IDs plus three warm-up images, with duplicates removed). Capture model-file byte sizes and process peak RSS via Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` (KiB); record baseline/import/load/warmup/complete-stage high-water marks, environment and completed image counts. Report absolute RSS including framework overhead; high-water marks are cumulative, not stage-specific current RSS. Label as a supplementary short-workload profile rather than a measured full-test peak. Keep model loading/inference in separate processes to avoid cross-model allocations. Retain frozen test predictions and accuracy results unchanged.

## Reproduce

```sh
python3 scripts/analyze_errors.py data/RxHandBD-ML/Test_Label.csv \
  results/trocr-2026-12-25-v1/trocr_predictions.csv \
  results/paddleocr-2026-12-25-v2/paddleocr_predictions.csv
```

[Structured taxonomy JSON](error-analysis-2026-12-25.json). Dataset source and license: [RxHandBD v3 attribution](../data/README.md). This is a research benchmark, not an OCR system validated for clinical use.
