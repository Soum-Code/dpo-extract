# DPO-Extract: improved spec (v2)

Status: council review on 2026-12-25; the split sizes below were updated the same day after reading the real records and before any scoring. Numbers marked (start) are starting values to tune on the dev set, not findings.

## Identity

- **Question the project answers:** once a grammar already guarantees valid JSON, does DPO on the model's own *content* errors improve extraction beyond the same amount of extra SFT?
- **Domain:** receipts, OCR text to nested JSON (line items, sub-items, subtotal, tax, payment, total).
- **Model:** Qwen2.5-1.5B-Instruct (Apache 2.0). Not Qwen2.5-3B-Instruct: its licence is `qwen-research`.
- **Training:** one Kaggle T4, `fp16`, QLoRA, resumable sessions.
- **Serving:** llama.cpp only, GGUF Q4_K_M, FastAPI, Pydantic v2, Windows 11, Ryzen 7 8840HS, CPU.
- **Stack:** PyTorch, Transformers, PEFT, TRL, bitsandbytes, llama.cpp, FastAPI, Pydantic v2, pytest. All versions pinned.
- **Budget:** free and open-source only.

## Working rules

- Output the plan for the active node and wait for confirmation before code or tool calls.
- Do not start a node until the previous exit gate is verified.
- No paid APIs, placeholder code, omitted hyperparameters, invented numbers, or DeepSpeed/FSDP/Ray.
- Local commands are PowerShell. Kaggle commands may be Linux.
- A null result is a valid result. Never tune on the test set or change a decision rule after seeing test scores.

## Decision rules, fixed before training

| Check | Rule |
|---|---|
| Is fine-tuning needed? | On dev, if few-shot base + grammar is within 2 F1 points (start) of SFT + grammar, make the task harder or stop and report it. |
| Is DPO worth running? | Requires at least 500 (start) distinct schema-valid content-error pairs from the SFT model. Otherwise stop at SFT and report it. |
| Did DPO help? | Yes only if the 95% paired bootstrap interval for field micro-F1, SFT+DPO minus SFT-continued, lies above 0. Both use grammar and Q4_K_M, on the real test set. |

## Systems compared

Every fine-tuned or base row runs with grammar off and on. The schema is written into the prompt in both cases, because llama.cpp does not show it to the model.

| System | Purpose |
|---|---|
| Base, few-shot | The baseline that could make training unnecessary |
| SFT | Effect of supervised tuning |
| SFT-continued | Extra SFT on the DPO prompts and chosen answers, same number of steps. Separates "DPO helped" from "more training helped" |
| SFT+DPO | The method under test |
| NuExtract-2.0-2B (MIT) | Off-the-shelf specialist, using its own template format, mapped to our schema |

## Data

**Real:** CORD v2, 1,000 annotated Indonesian receipts, CC BY 4.0. Use the annotated words as OCR text, in reading order. 846 remain after removing 79 repeated texts and 75 receipts with ambiguous or unrecoverable labels. Re-split by near-duplicate group:

| Split | Receipts | Used for |
|---|---|---|
| SFT | 300 | Supervised training |
| Pair mining | 160 | Sampling SFT errors. Never seen in SFT |
| Dev | 86 | Tuning and checkpoint choice |
| Test | 300 | Final scoring, once |

**Synthetic, training only:** sample gold records from the Pydantic models, render them as noisy receipt text with a seeded generator. About 3,000 for SFT and 1,000 for pair mining (start), with different templates and item pools in each.

**Gold-label rules:**

- Every gold value must be recoverable from the final text. If noise destroyed it, set the field to `null` or drop the example. Otherwise training rewards invention.
- Write down when a value is copied, normalised or `null`. The model never infers missing values.
- Hand-audit 50 random test receipts and publish the label error rate.

**Known limits:** CORD is public, so the base model or NuExtract may have seen it. State this in the model card. Results apply to Indonesian receipts, not to documents in general.

## Preference pairs

1. Sample 4 completions per mining prompt from the SFT model (start). Time 50 prompts first and budget the full run.
2. Score each against gold.
3. **Chosen:** the gold JSON. Passing Pydantic is not enough, since a valid object can be entirely wrong.
4. **Rejected:** schema-valid but wrong. Examples: invented value, missed field, item attached to the wrong parent, dropped line, badly normalised amount.
5. Cap invalid-JSON rejects at 20% (start).
6. Compare chosen and rejected token lengths. If rejects are mostly shorter, rebalance, or DPO may learn "longer is better" and over-extract.
7. Serialise chosen and rejected identically (key order, spacing), so DPO cannot learn formatting.

## Metrics

- **Headline:** field micro-F1 with grammar on.
- **Also:** macro-F1, exact-record match, invented-value rate on fields where gold is `null`, parse rate, Pydantic validity, and arithmetic consistency (items against subtotal and total; not implemented).
- **List items:** one-to-one matching that maximises matched fields. Unmatched predicted items are false positives, unmatched gold items are false negatives.
- **Normalisation:** case, whitespace and number format, defined once and unit-tested.
- **Uncertainty:** 10,000 paired bootstrap resamples over receipts.
- **Quantisation:** F16 against Q4_K_M for SFT and SFT+DPO.
- **Speed:** tokens/s and p50/p95 latency with fixed threads, context, prompt set and warm-up. Record the llama.cpp build.

## Execution graph

### NODE_0_SPEC
Output: Pydantic schemas, null and normalisation rules, metric definitions, decision rules, folder tree.

Grammar limits to design around: llama.cpp enforces `minimum`/`maximum` only for integers, has gaps in nested `$ref`, and cannot run custom Pydantic validators.

**Gate:** the scorer passes hand-written cases, including reordered, missing and extra list items.

### NODE_1_THIN_SLICE
Output: 20 receipts through the whole path: prompt, tiny adapter, merge, GGUF, llama.cpp with grammar, FastAPI, scorer. Also the few-shot base and NuExtract scores on dev.

**Gate:** the chat template gives identical token IDs in Transformers and llama.cpp. Grammar output passes Pydantic, or every failure is explained. Baseline dev numbers are saved.

### NODE_2_DATA_SFT
Output: data builder, leakage and recoverability checks, SFT training script, and an error breakdown on dev.

Config (start): LoRA r=16, alpha=32, 4-bit NF4, lr 2e-4, 2 epochs, batch 4 with accumulation 4, sequence limit 2,048. Drop over-long examples instead of truncating them.

**Gate:** no near-duplicates across splits, measured VRAM peak under 14 GB, resume from checkpoint works, and the fine-tuning rule passes on dev.

### NODE_3_DPO
Output: pair miner, DPO script, SFT-continued script.

Config (start): continue the SFT adapter, beta 0.1, 1 epoch, batch 1 with accumulation 16 (2 x 8 may not fit a T4), learning rate 1e-5 or 5e-5 chosen on dev for both methods, gradient checkpointing on. Set explicitly: `fp16=True`, `bf16=False`, `max_length=None` after filtering. TRL otherwise turns `bf16` on and cuts sequences at 1,024 tokens, which can remove the end of the JSON. Pick checkpoints by dev F1, not by reward margin.

**Gate:** the pair-count rule passes, and both runs finish with matched steps. If the rule fails, skip to Node 4 and report why.

### NODE_4_EVAL
Output: one test run over all systems, saved predictions, results JSON and table with intervals, and 30 errors read and categorised by hand.

Optional, only if time allows: DPO on invalid-JSON rejects against DPO on content-error rejects.

**Gate:** the table regenerates from saved predictions with one command. The DPO result is stated as helped, did not help, or inconclusive.

### NODE_5_HARDEN
Output: README, model card with CORD attribution, and CI running lint, scorer tests and schema tests on fixtures. CI never trains. A Dockerfile is optional.

**Gate:** a clean clone runs the server and rescoring with one PowerShell sequence.

## Response format for each node

1. ACTIVE_NODE
2. DEPENDENCIES_VERIFIED
3. DELIVERABLE
4. VERIFICATION_COMMAND
5. NEXT_NODE

## Sources checked

- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct): licences
- [TRL DPO trainer](https://huggingface.co/docs/trl/main/en/dpo_trainer): defaults. This is the development version, so recheck against the pinned release
- [llama.cpp grammars](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md): schema limits
- [CORD](https://github.com/clovaai/cord): licence, size, annotation structure
- [NuExtract-2.0-2B](https://huggingface.co/numind/NuExtract-2.0-2B): licence
- [arXiv 2609.23742](https://arxiv.org/abs/2609.23742) (abstract page only): grammar raised schema validity to 100% in 0.6B-4B models, while content errors remained
