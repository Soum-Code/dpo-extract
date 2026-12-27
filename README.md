# DPO-Extract

Turns receipt text into strict, typed JSON with a 1.5B open model, served on a laptop CPU.

It is also an experiment with one question:

> A grammar can already force valid JSON. Does DPO on the model's own *content* errors then beat the same amount of extra supervised training?

**Answer: this run gives no evidence that it does.** On 300 real test receipts:

- **Supervised fine-tuning (SFT) worked.** Field F1 rose from 54.9 (few-shot base model) to 92.2, and 59.7% of receipts came out fully correct.
- **DPO made no clear difference.** It scored 0.7 points above the same amount of extra SFT, with a 95% interval of -0.3 to +2.1.
- **The DPO comparison is exploratory.** The SFT model made too few mistakes to meet the minimum set in advance (336 pairs, 500 needed), so by the project's own rule the main result is the SFT model.

## What it does

Input, a real receipt from the dev set:

```text
1 Viet Milk Coffee 18,000
+Ice
+S
+strong
Subtotal 18.000
Total 18.000
CASH 19.000
Kembalian 1.000
```

The correct answer the model is scored against:

```json
{
  "items": [
    {
      "name": "Viet Milk Coffee",
      "quantity": 1,
      "unit_price": null,
      "discount": null,
      "price": 18000,
      "modifiers": [
        {"name": "+Ice", "price": null},
        {"name": "+S", "price": null},
        {"name": "+strong", "price": null}
      ]
    }
  ],
  "subtotal": 18000, "discount": null, "service_charge": null, "tax": null,
  "total": 18000, "cash": 19000, "change": 1000, "card": null, "e_money": null
}
```

The hard part is meaning, not brackets. `18,000` and `18.000` are the same amount, `Kembalian` is change, and `+Ice` belongs to the coffee. Anything not printed must be `null`, never guessed.

## How it works

```mermaid
flowchart LR
    A[Real and synthetic receipts] --> B[QLoRA SFT]
    B --> C[Sample answers on unseen receipts]
    C --> D[Pairs: correct vs valid but wrong]
    D --> E[DPO]
    D --> F[SFT-continued: the control]
    B & E & F --> G[GGUF Q4_K_M]
    G --> H[Score on 300 real receipts]
    G --> I[FastAPI on a laptop CPU]
```

## Status

| Part | State |
|---|---|
| Data, scorer, local API, training and evaluation code | Done and tested |
| SFT, DPO and SFT-continued on a T4 | Done (2.6 hours) |
| Dev and test scores, trained models and baselines | Done |
| Laptop speed | Done |
| Trained weights | Not published |

## Training

Field micro-F1 on the 86 dev receipts, measured during training with the merged half-precision model and no grammar, so not directly comparable with the llama.cpp tables:

| Model | Learning rate | Dev F1 |
|---|---|---|
| SFT | 2e-4 | 91.5 |
| DPO | 1e-5 (chosen) | 91.2 |
| DPO | 5e-5 | 87.1 |
| SFT-continued | 1e-5 (chosen) | 90.7 |
| SFT-continued | 5e-5 | 90.2 |

**The pair rule failed.** Mining took 4,640 samples from the SFT model and found 336 distinct content errors; the rule fixed in advance needs 500. By that rule the main result stops at SFT. DPO and its control were still trained, on 343 pairs for 22 steps each. Their test comparison is exploratory: it cannot support a claim that DPO helps. This was written before any trained model was scored on the test set.

## Test results (300 receipts)

| System | Field micro-F1 | Exact receipt | Schema valid |
|---|---|---|---|
| DPO + grammar (exploratory) | 92.5 | 60.3 | 100.0 |
| **SFT + grammar** | **92.2** | **59.7** | **99.7** |
| SFT, no grammar | 91.8 | 59.7 | 99.0 |
| SFT-continued + grammar | 91.8 | 61.3 | 99.7 |
| NuExtract-2.0-2B, amounts copied as text | 64.9 | 3.7 | 99.0 |
| NuExtract-2.0-2B + grammar | 55.4 | 3.3 | 99.0 |
| NuExtract-2.0-2B | 55.2 | 3.3 | 98.3 |
| Qwen2.5-1.5B, 3 examples + grammar | 54.9 | 3.3 | 88.7 |
| Qwen2.5-1.5B, 3 examples | 49.2 | 3.3 | 72.7 |

| Comparison | F1 difference | 95% interval |
|---|---|---|
| DPO minus SFT-continued | +0.7 | -0.3 to +2.1 |
| DPO minus SFT | +0.3 | -0.5 to +1.1 |
| SFT-continued minus SFT | -0.4 | -1.8 to +0.6 |
| SFT minus few-shot base | +37.3 | +33.6 to +41.2 |
| SFT minus NuExtract, amounts as text (no grammar) | +27.4 | +24.8 to +30.0 |
| SFT: grammar on minus off | +0.4 | 0.0 to +1.1 |
| Few-shot base: grammar on minus off | +5.7 | +3.8 to +7.9 |

All are Q4_K_M files run with llama.cpp, and every row in the second table uses the grammar unless it says otherwise. F1 counts every wrong, missing and invented value; "exact receipt" means every field is right. The trained models were scored on a T4 GPU and the baselines on Kaggle CPUs; accuracy on the laptop CPU was not measured. The full tables, including F16 runs, are in [results/test.md](results/test.md).

- **After fine-tuning the grammar hardly matters.** It helps the base model a lot, but the SFT model already writes valid JSON 99% of the time.
- **Shrinking to 4 bits costs some accuracy.** The loss is clear for DPO (-0.9, interval -1.9 to -0.1) and SFT-continued (-1.6, -2.9 to -0.4), but not for SFT (-0.5, -2.0 to +1.5).
- **DPO's small lead is fragile.** At F16 it is only +0.1 (-0.9 to +1.2), though the change between Q4 and F16 is itself within noise (+0.6, -0.7 to +2.2). Leaving out one receipt (`train-584`), where SFT-continued ran out of output tokens, cuts the Q4 lead from +0.7 to +0.5. These checks were added after the test scores were seen.
- **NuExtract was not fine-tuned here,** and was never told that `38.636` means 38,636. In the "copied as text" row it copies each amount as printed and this project's number rules convert it, which is the fairer comparison.

### What the SFT model still gets wrong

120 of the 299 readable test answers contain an error. Claude read 30 of them, picked at random ([list](results/error_review.json)):

| Kind of error | Receipts |
|---|---|
| Item names and extras: wrapped names, or an extra treated as an item (and the reverse) | 13 |
| Totals and payments put in the wrong field | 9 |
| Quantity or price of an item | 6 |
| Items mixed up or skipped on a long receipt | 2 |

In 2 of the 30 the model returned the last digits of a card number as the amount paid (`VISA 8945 47,000` gave 8945). Check amounts before relying on them.

## Laptop speed

SFT model, Q4_K_M, Ryzen 7 8840HS, 8 CPU threads, 30 dev receipts:

| Median | 95th percentile | Output tokens per second |
|---|---|---|
| 9.9 s | 19.9 s | 10.9 |

Tokens per second includes reading the prompt. These receipts are shorter than usual (median 107 output tokens, against 129 on the test set), so expect typical receipts to take somewhat longer. Other programs were using about 15-25% of the CPU just before the run, so a quiet laptop may be faster.

## Dev results (86 receipts)

| System | Field micro-F1 | Exact receipt | Schema valid |
|---|---|---|---|
| DPO + grammar | 91.7 | 62.8 | 100.0 |
| SFT + grammar | 90.8 | 64.0 | 100.0 |
| SFT-continued + grammar | 89.7 | 59.3 | 100.0 |
| NuExtract-2.0-2B, amounts copied as text | 66.8 | 2.3 | 98.8 |
| Qwen2.5-1.5B, 3 examples + grammar | 55.9 | 3.5 | 95.3 |
| Qwen2.5-1.5B, no examples + grammar | 36.9 | 0.0 | 87.2 |

Fine-tuning passes its rule: the gap to the few-shot base is 34.9 points and the rule needs more than 2. DPO leads SFT-continued by 2.0 points here (+0.1 to +4.9), but learning rates were chosen on these receipts and the lead did not hold up on the test set. The remaining rows are in [results/dev.md](results/dev.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/). No compiler or GPU.

```powershell
uv sync
uv run pytest -q
uvx hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models
$env:MODEL_PATH = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
uv run uvicorn dpo_extract.server:app
```

In a second window:

```powershell
$body = @{ text = "2x TEH BOTOL 10.000`nTOTAL 10.000`nTUNAI 20.000`nKEMBALI 10.000" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/extract -Method Post -ContentType application/json -Body $body
```

The download is the untrained base model (1.1 GB), which still makes many mistakes. The server handles one request at a time. Set `$env:THREADS` to change the thread count (default 8).

## Reproduce the experiment

Training needs a Kaggle account with an API token in `kaggle.json`, and `pip install kaggle`. Both jobs are private kernels.

```powershell
$env:PYTHONPATH = "."
python kaggle/push.py train --push
# Wait until the training kernel has finished (about 3 hours), then:
python kaggle/push.py evaluate --splits dev,test --runs sft,dpo,sft-continued,sft-f16,dpo-f16,sft-continued-f16 --push
uv run python scripts/report.py --split test
```

The evaluate command scores only the trained models. Leave out `--runs` to rerun the baselines too; otherwise the report uses the saved baseline predictions in `results/`. Copy the evaluation output's `results/` folder here before the last command. To rebuild the data, run `scripts/build_cord.py` (add `--with pyarrow --with huggingface-hub` to `uv run`), then `scripts/build_synth.py`.

## How the comparison is kept fair

- **Real test data:** 300 [CORD](https://github.com/clovaai/cord) receipts. Repeated texts are removed and near-duplicates never cross splits. Synthetic receipts are used only for training.
- **Preference pairs:** chosen is the correct answer. Rejected is the SFT model's own output that fits the schema but has a wrong value. At most 20% of pairs may use broken JSON instead.
- **Control:** SFT-continued sees the same prompts, correct answers and number of steps as DPO. The pairs and training logs are in [results/train](results/train/).
- **Pair rule fixed in advance:** at least 500 distinct content-error pairs, otherwise the result stops at SFT. It failed with 336.
- **Rule fixed in advance:** DPO "helped" only if the 95% paired bootstrap interval against SFT-continued is above zero.
- **Label noise:** in a check of 50 test receipts, 9 of 713 labelled values were disputable (1.3%). Smaller differences than that mean little.

## Project layout

| Path | Contents |
|---|---|
| `dpo_extract/` | Schema, number rules, prompt, scorer, llama.cpp engine and API |
| `scripts/` | Build the data, run a model over a split, write the results table, measure speed |
| `train/` | SFT, pair mining, DPO and its control |
| `kaggle/` | Run training and evaluation as private Kaggle kernels |
| `data/`, `results/` | Final splits, saved predictions and scores |
| `tests/` | Fast tests that need no model or GPU |

[SPEC.md](SPEC.md) has the full design and decision rules. [MODEL_CARD.md](MODEL_CARD.md) covers data, limits and licences.

## Credits

Receipt annotations come from [CORD v2](https://github.com/clovaai/cord) by Clova AI (CC BY 4.0), converted to a new schema. The base model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0).
