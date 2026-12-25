# Comparative OCR benchmark - 2026-12-25

Both frozen recognition-only checkpoints were evaluated on the identical official RxHandBD v3 ML test split (1,115 crops); all IDs and exact reference labels were checked against the local dataset. No test crop was excluded. No model was fine-tuned.

## Results

| Metric | TrOCR | PaddleOCR |
|---|---:|---:|
| Pooled CER (%) ↓ | 75.32 | 56.91 |
| Pooled WER (%) ↓ | 175.34 | 93.29 |
| Exact match (%) ↑ | 7.89 | 9.51 |
| Processing failures (count; %) ↓ | 0; 0.00 | 0; 0.00 |
| Mean recorded latency (ms) ↓ | 2469.20 | 46.58 |
| Median recorded latency (ms) ↓ | 2479.75 | 45.15 |
| 95th-percentile recorded latency (ms) ↓ | 3205.78 | 58.55 |
| Timed crops | 1115 | 1115 |

## Directional hypothesis and interpretation

The proposal hypothesized lower pooled CER for TrOCR (Δ = CER(TrOCR) − CER(PaddleOCR) < 0). Observed Δ = **+18.40 percentage points**, and the one-sided 95% paired-bootstrap upper confidence bound = **+21.17 points** (10,000 paired resamples, seed 42). The upper bound is not below zero, so we do not reject H0; the stated TrOCR-superiority hypothesis is not supported. PaddleOCR had lower observed pooled CER and WER, and higher exact-match accuracy. The result alone is not a formal reverse-direction test.

Recorded median latency was about 54.9× lower for PaddleOCR under these run conditions. Both used the same reported Intel Xeon 2.20 GHz CPU model, four logical CPUs and two configured inference threads, batch size 1, Python 3.13.18 and identical reported OS. However PaddleOCR recorded OMP_NUM_THREADS=1 with MKL-DNN enabled while TrOCR had no explicit OMP setting and used PyTorch; they ran in distinct Kaggle workers. Treat the latency comparison as observed, not a strictly controlled hardware/thread equivalence. Both measure model-specific preprocessing through decoded output, excluding disk I/O, model loading and warmup.

WER can exceed 100% because edit distance includes inserted words. Complete processing coverage is not recognition accuracy; both exact-match rates are low.

## Reproducibility and limitations

- Unicode NFC, trimmed/collapsed whitespace; case, digits, punctuation, decimals and units preserved. Runtime errors and blank outputs would count as empty predictions.
- Paired crop-level bootstrap does not adjust for dependence among crops from the same prescription or writer. No group-level identifiers are used here.
- Recognition is on word crops, not full prescriptions; no clinical reliability is established. [Domain-specific error taxonomy and supplementary model size/peak memory analysis](error-analysis-2026-12-25.md) are now available; these are follow-up results, not measurements of peak memory during the original timed runs. The matched 30-training-crop RAM profile recorded 1,848.36 MiB (TrOCR) versus 910.24 MiB (PaddleOCR), supporting the anticipated direction of the memory trade-off for this workload.
- [TrOCR prediction CSV](trocr-2026-12-25-v1/trocr_predictions.csv), [TrOCR metadata](trocr-2026-12-25-v1/trocr_run_metadata.json), [PaddleOCR prediction CSV](paddleocr-2026-12-25-v2/paddleocr_predictions.csv), [PaddleOCR metadata](paddleocr-2026-12-25-v2/paddleocr_run_metadata.json), [machine-readable comparison](comparison-2026-12-25.json).
- Reproduce the paired analysis from the repository root:

  `python3 scripts/compare_ocr.py results/trocr-2026-12-25-v1/trocr_predictions.csv results/paddleocr-2026-12-25-v2/paddleocr_predictions.csv --seed 42`
