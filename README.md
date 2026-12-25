# Handwritten Prescription OCR Benchmark

CSE Group 7 research: compare frozen pretrained TrOCR and PaddleOCR recognition models on the same RxHandBD v3 ML test crops. This is a research benchmark, not a clinical system.

## Repository layout

- `notebooks/trocr_benchmark.ipynb`: exported Kaggle notebook source, with execution outputs cleared for readable history.
- `notebooks/paddleocr_benchmark.ipynb`: recognition-only PaddleOCR benchmark notebook; successful saved Kaggle version 2, outputs cleared.
- `scripts/compare_ocr.py`: paired comparison, pooled CER/WER, exact match, latency and fixed-seed paired bootstrap.
- `data/RxHandBD-ML/`: original extracted train/test images and labels; see [dataset attribution](data/README.md).
- `results/`: versioned prediction CSVs and run metadata.

## Reproduce on Kaggle

1. Attach the official RxHandBD v3 ML archive or extracted folder as a Kaggle input.
2. Open the TrOCR notebook, enable internet for the public model, select CPU, and run cells in order.
3. Confirm the manifest contains 4,463 train images and 1,115 test images. The notebook records the model revision, versions, and device, warms on training images, then evaluates the held-out test set at batch size 1.
4. Use **Save Version → Save & Run All (Commit)** to preserve outputs after the session expires. From the completed version’s Output tab, download `trocr_predictions.csv` and `trocr_run_metadata.json`. Store both files together by run.

## Benchmark tracking

- [x] TrOCR dataset loading and inference completed in Kaggle (1,115 outputs; all status `ok` in the first verified run).
- [x] Preserve verified TrOCR predictions and run metadata from Kaggle version 1 (2026-12-25).
- [x] Run the frozen PaddleOCR recognition model on the identical test split.
- [x] Compare coverage, processing failures, pooled CER, WER, exact match, observed latency and directional paired bootstrap. See [comparison report](results/comparison-2026-12-25.md).
- [x] Character-level and available domain-specific error categorization, plus pinned weight-file size comparison. See [error analysis](results/error-analysis-2026-12-25.md).
- [ ] Measure comparable peak CPU process memory in a separate matched profiling run; original inference runs did not capture peak RSS.

The number of successful inference calls is not recognition accuracy.

## Saved TrOCR run

- [Kaggle notebook, version 1 (2026-12-25)](https://www.kaggle.com/code/merhawitkahsaygidey/notebook4aacca524c?scriptVersionId=387915710), named TrOCR CPU - complete test benchmark.
- [Prediction CSV](results/trocr-2026-12-25-v1/trocr_predictions.csv) and [run metadata JSON](results/trocr-2026-12-25-v1/trocr_run_metadata.json). Both are unchanged exports from the same saved version.
- Validated all 1,115 distinct test IDs and their exact reference labels against the official ML test split. Status counts: 1,115 ok, 0 blank, 0 inference errors, 0 invalid source. CPU, batch size 1. Mean inference latency 2,469.20 ms; median 2,479.75 ms (includes preprocessing, generation and decoding, excludes image file decoding). Recognition accuracy metrics are a separate evaluation step.
- Metadata records model revision, package versions, loaded generation config and hardware/thread settings.

## PaddleOCR setup

See the [private PaddleOCR Kaggle notebook](https://www.kaggle.com/code/merhawitkahsaygidey/rxhandbd-paddleocr-cpu-benchmark/edit). The benchmark uses frozen `en_PP-OCRv5_mobile_rec`, CPU with two inference threads, batch size 1, the same official splits, and a training-only BGR input preflight. Version 1 failed importing legacy LangChain modules; version 2 fixed the isolated Kaggle dependency pins without changing model or inference settings. [Verified PaddleOCR predictions and metadata](results/paddleocr-2026-12-25-v2/) contain 1,115 successful and paired test rows. [Comparison report](results/comparison-2026-12-25.md) and [JSON](results/comparison-2026-12-25.json) document the results, hypothesis test, and latency comparability limitations.
