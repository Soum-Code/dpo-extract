# Model card: DPO-Extract

**Status:** trained, not yet scored on the test set. No weights are published. Mining found 336 content-error pairs against the 500 required, so the main model is SFT and the DPO model is exploratory.

## Intended use

Extracting items, amounts and payments from the text of Indonesian shop and restaurant receipts. Check amounts before using them for accounting. Not suitable for other documents, other languages or images.

## Setup

| | |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct (Apache 2.0), revision `989aa79` |
| Method | QLoRA SFT, then DPO on the model's own content errors |
| LoRA | r 16, alpha 32, all linear layers except the output layer, 4-bit NF4 |
| SFT | learning rate 2e-4, 2 epochs, batch 4 x 4 |
| DPO and SFT-continued | 1 epoch, batch 1 x 16, learning rate 1e-5 or 5e-5 chosen on dev; DPO beta 0.1 |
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

- Removing ambiguous receipts makes the test set somewhat easier than raw CORD.
- CORD's text covers only annotated words, so shop headers and most clutter are missing. Text straight from an OCR engine will be harder.
- 13 test receipts have the same items and total as a training receipt. Reports also give each comparison without them.
- CORD is public, so the base model or NuExtract may have seen it.
- About 1.3% of labelled test values are disputable (`results/label_audit.json`). An AI (Claude) did that check, not a human annotator.
- Synthetic receipts are longer and tidier than real ones.
