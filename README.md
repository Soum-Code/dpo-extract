# DPO-Extract

Turns receipt text into strict, typed JSON with a 1.5B open model, served on a laptop CPU.

It is also an experiment with one question:

> A grammar can already force valid JSON. Does DPO on the model's own *content* errors then beat the same amount of extra supervised training?

**Training is done; the test scores are not in yet.** The SFT model made too few mistakes to pass the pair rule for DPO, so the main result will stop at SFT. See [training](#training).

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
| Dev baselines | Few-shot base and NuExtract scored |
| SFT, DPO and SFT-continued on a T4 | Done (2.6 hours) |
| Test baselines | Few-shot base and NuExtract scored |
| Test results for the trained models | Not measured yet |
| Laptop speed | Not measured yet |

## Training

Field micro-F1 on the 86 dev receipts, measured during training with the 4-bit model and no grammar, so not directly comparable with the llama.cpp tables below:

| Model | Learning rate | Dev F1 |
|---|---|---|
| SFT | 2e-4 | 91.5 |
| DPO | 1e-5 (chosen) | 91.2 |
| DPO | 5e-5 | 87.1 |
| SFT-continued | 1e-5 (chosen) | 90.7 |
| SFT-continued | 5e-5 | 90.2 |

**The pair rule failed.** Mining took 4,640 samples from the SFT model and found 336 distinct content errors; the rule fixed in advance needs 500. By that rule the main result stops at SFT. DPO and its control were still trained, on 343 pairs for 22 steps each. Their test comparison is exploratory: it cannot support a claim that DPO helps. This was written before any trained model was scored on the test set.

## Dev baselines (86 receipts)

| System | Field micro-F1 | Exact receipt | Schema valid |
|---|---|---|---|
| NuExtract-2.0-2B, amounts copied as text | 66.8 | 2.3 | 98.8 |
| NuExtract-2.0-2B | 60.6 | 3.5 | 98.8 |
| NuExtract-2.0-2B + grammar | 60.2 | 3.5 | 100.0 |
| Qwen2.5-1.5B, 3 examples + grammar | 55.9 | 3.5 | 95.3 |
| Qwen2.5-1.5B, 3 examples | 52.6 | 2.3 | 83.7 |
| Qwen2.5-1.5B, no examples + grammar | 36.9 | 0.0 | 87.2 |
| Qwen2.5-1.5B, no examples | 0.0 | 0.0 | 0.0 |

All are Q4_K_M files run with llama.cpp. F1 counts every wrong, missing and invented value; "exact receipt" means every field is right. NuExtract was never told that `38.636` means 38,636 here, which costs it many amounts. In the "copied as text" row it copies each amount as printed and this project's number rules convert it, so that is the fairer comparison. The grammar does not reach 100% on the base model because some replies loop until the token limit. With no examples and no grammar the model writes amounts as text (`"72.000"`), so every reply breaks the schema.

## Test baselines (300 receipts)

| System | Field micro-F1 | Exact receipt | Schema valid |
|---|---|---|---|
| NuExtract-2.0-2B, amounts copied as text | 64.9 | 3.7 | 99.0 |
| NuExtract-2.0-2B + grammar | 55.4 | 3.3 | 99.0 |
| NuExtract-2.0-2B | 55.2 | 3.3 | 98.3 |
| Qwen2.5-1.5B, 3 examples + grammar | 54.9 | 3.3 | 88.7 |
| Qwen2.5-1.5B, 3 examples | 49.2 | 3.3 | 72.7 |

The grammar adds 5.7 points to few-shot Qwen (95% interval +3.8 to +7.9). Nothing is tuned on these receipts.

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
python kaggle/push.py evaluate --splits dev,test --runs sft,dpo,sft-continued,sft-f16,dpo-f16,sft-continued-f16 --push
uv run python scripts/report.py --split test
```

Copy the evaluation output's `results/` folder here before the last command. To rebuild the data, run `scripts/build_cord.py` (add `--with pyarrow --with huggingface-hub` to `uv run`), then `scripts/build_synth.py`.

## How the comparison is kept fair

- **Real test data:** 300 [CORD](https://github.com/clovaai/cord) receipts. Repeated texts are removed and near-duplicates never cross splits. Synthetic receipts are used only for training.
- **Preference pairs:** chosen is the correct answer. Rejected is the SFT model's own output that fits the schema but has a wrong value. At most 20% of pairs may use broken JSON instead.
- **Control:** SFT-continued sees the same prompts, correct answers and number of steps as DPO.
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
