# Model card: DPO-Extract

**Status:** trained and scored. No weights are published. The main model is SFT. The DPO model is exploratory, because mining found 336 content-error pairs against the 500 required.

## Results

| 300 test receipts, Q4_K_M + grammar | Field micro-F1 | Exact receipt | Schema valid |
|---|---|---|---|
| SFT | 92.2 | 59.7 | 99.7 |
| DPO (exploratory) | 92.5 | 60.3 | 100.0 |
| SFT-continued (control) | 91.8 | 61.3 | 99.7 |
| Few-shot base model | 54.9 | 3.3 | 88.7 |

DPO minus SFT-continued is +0.7 points (95% interval -0.3 to +2.1): no clear difference. The SFT model takes a median of 9.9 s per receipt on a Ryzen 7 8840HS with 8 threads, on 30 dev receipts that are shorter than usual.

## Intended use

Extracting items, amounts and payments from the text of Indonesian shop and restaurant receipts. Check amounts before using them for accounting. Not suitable for other documents, other languages or images.

## Setup

| | |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct (Apache 2.0), revision `989aa79` |
| Method | QLoRA SFT, then DPO on the model's own content errors |
| LoRA | r 16, alpha 32, all linear layers except the output layer, 4-bit NF4 |
| SFT | learning rate 2e-4, 2 epochs, batch 4 x 4 |
| DPO and SFT-continued | 1 epoch, batch 1 x 16, learning rate 1e-5 (chosen on dev over 5e-5); DPO beta 0.1 |
| Precision and seed | fp16, seed 42 |
| Served as | GGUF Q4_K_M, llama.cpp, greedy decoding, JSON grammar |

## Data

| Split | Real (CORD v2) | Synthetic |
|---|---|---|
| SFT | 300 | 3,000 |
| Pair mining | 160 | 1,000 |
| Dev | 86 | 0 |
| Test | 300 | 0 |

CORD v2 by Clova AI (Park et al., 2019) is licensed CC BY 4.0. This project uses its text annotations, converted to a new schema with normalised amounts. Of 1,000 receipts, 79 repeated texts and 75 with ambiguous or unrecoverable labels were removed.

## Known limits

- About 4 in 10 test receipts have at least one wrong field. The model sometimes returns card digits as the amount paid.
- Two dev receipts (`train-421`, `train-435`) have a printed tax amount but a `null` label, because the data builder drops amounts printed beside a percentage. This lowers the three trained models' dev F1 by about 0.1. No test receipt is affected.
- One training seed was run, so the intervals cover the choice of receipts, not variation between training runs.
- Removing ambiguous receipts makes the test set somewhat easier than raw CORD.
- CORD's text covers only annotated words, so shop headers and most clutter are missing. Text straight from an OCR engine will be harder.
- 13 test receipts have the same items and total as a training receipt. `results/test.json` also gives each comparison without them.
- CORD is public, so the base model or NuExtract may have seen it.
- About 1.3% of labelled test values are disputable (`results/label_audit.json`). An AI (Claude) did that check, not a human annotator.
- Synthetic receipts are longer and tidier than real ones.
