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

## 4. Peak CPU process memory: matched supplementary profile

The original 1,115-crop runs recorded latency and accuracy but did not measure peak RSS. A separate [saved Kaggle CPU profile, version 1](https://www.kaggle.com/code/merhawitkahsaygidey/rxhandbd-ocr-cpu-ram-profile?scriptVersionId=387955830) completed successfully in 240.5 s on 2026-12-25. Both frozen checkpoints used their original preprocessing, package versions, CPU settings and batch size 1, in **separate fresh sequential processes in the same Kaggle worker** (Intel Xeon @ 2.20 GHz, four CPUs available, Python 3.13.18, Linux). Two inference threads were configured for each model, preserving framework-specific settings including Paddle's OMP_NUM_THREADS=1 and MKL-DNN FP32, and TrOCR's unset OMP setting. Public model files were downloaded before the processes ran. Both models warmed on the first three sorted training IDs (P1116–P1118) then processed 30 identical training crops (P1119–P1148), without touching the held-out test predictions. All 33 crop SHA-256 values match the official dataset stored in this repository, the recorded revisions and package/thread settings match the original benchmarks, and both completed 30/30 measured crops with zero blanks.

| Supplementary resource metric | TrOCR | PaddleOCR |
|---|---:|---:|
| Actual serialized weight bytes | 1,333,384,464 | 7,772,315 |
| Peak process RSS (KiB, Linux ru_maxrss) | 1,892,720 | 932,088 |
| Peak process RSS (MiB) | 1,848.36 | 910.24 |
| Current RSS after profile (MiB, /proc/self/status) | 1,827.82 | 910.65 |
| Warmup images | 3 | 3 |
| Profiled training images, complete | 30/30 | 30/30 |

The serialized weight file was about 171.56× larger for TrOCR. Its observed peak process RSS was about 2.03× PaddleOCR's (PaddleOCR used 50.75% less by this measure), supporting the anticipated direction of the memory trade-off **for this specific workload**.

Peak RSS is the cumulative process high-water mark from Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss`, covering framework imports, model loading, warmup and 30-crop inference, not incremental RAM allocated solely to weights or an isolated inference-only peak. The initial `ru_maxrss` readings were 899,092 KiB in both subprocesses despite current RSS of 23,472 KiB, consistent with inherited pre-exec high-water accounting. Both final high-water values exceeded that shared baseline, so the final comparison is usable, but the early stage high-water values should not be interpreted as actual stage-specific peak memory. Linux's separate RSS counters can differ slightly (Paddle's final current RSS is 416 KiB above its recorded high-water mark); the table retains the raw measurements and reports the approximately twofold difference, not exact byte-level memory consumption. Each model ran once; input lengths, allocator/cache behavior, and longer workloads may change peak memory. This is a short matched training-only profile rather than a measured peak across all 1,115 test crops or a whole-system RAM measurement.

Artifacts: [saved profile JSON](ram-profile-2026-12-25-v1/ocr_ram_profile.json), [reproducible notebook](../notebooks/ram_profile.ipynb). The original downloaded JSON SHA-256 is `3153ba16bb2e160dca72a88a3ef444cf99b040b54b53a374ec2e7265490222ec`; the original Kaggle notebook download SHA-256 is `970a57e2f6f21d98b4e3034c96c614010b10e0aff2265c9b82868fc21f8f5beb` (repository copy retains source and clears outputs and ephemeral metadata). Both the saved notebook outputs and committed Kaggle logs agree with the JSON.

## Reproduce

```sh
python3 scripts/analyze_errors.py data/RxHandBD-ML/Test_Label.csv \
  results/trocr-2026-12-25-v1/trocr_predictions.csv \
  results/paddleocr-2026-12-25-v2/paddleocr_predictions.csv
```

[Structured taxonomy JSON](error-analysis-2026-12-25.json). Dataset source and license: [RxHandBD v3 attribution](../data/README.md). This is a research benchmark, not an OCR system validated for clinical use.
