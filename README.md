# Handwritten Prescription OCR Benchmark

CSE Group 7 research: compare frozen pretrained TrOCR and PaddleOCR recognition models on the same RxHandBD v3 ML test crops. This is a research benchmark, not a clinical system.

## Repository layout

- `notebooks/trocr_benchmark.ipynb`: exported Kaggle notebook source, with execution outputs cleared for readable history.
- `data/RxHandBD-ML/`: original extracted train/test images and labels; see [dataset attribution](data/README.md).
- `results/`: versioned prediction CSVs and run metadata.

## Reproduce on Kaggle

1. Attach the official RxHandBD v3 ML archive or extracted folder as a Kaggle input.
2. Open the TrOCR notebook, enable internet for the public model, select CPU, and run cells in order.
3. Confirm the manifest contains 4,463 train images and 1,115 test images. The notebook records the model revision, versions, and device, warms on training images, then evaluates the held-out test set at batch size 1.
4. Download `trocr_predictions.csv` and `trocr_run_metadata.json` from Output → `/kaggle/working` before ending the session. Store outputs together by run.

## Benchmark tracking

- [x] TrOCR dataset loading and inference completed in Kaggle (1,115 outputs; all status `ok` in the first verified run).
- [ ] Preserve regenerated TrOCR prediction artifacts.
- [ ] Run the frozen PaddleOCR recognition model on the identical test split.
- [ ] Compare coverage, errors, CER, WER, exact match and latency. Match hardware, batch size and relevant runtime configuration for any latency comparison.

The number of successful inference calls is not recognition accuracy.
