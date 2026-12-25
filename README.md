# DPO-Extract

Turns receipt text into strict JSON with a 1.5B model that runs on a laptop CPU, and tests one question:

> A grammar can already force valid JSON. Does DPO on the model's own *content* errors then beat the same amount of extra supervised training?

## Status

| Part | State |
|---|---|
| Data, scorer, grammar-constrained serving, training and evaluation code | Done and tested |
| Baselines on the dev set | Few-shot base and NuExtract scored (below) |
| SFT, DPO and SFT-continued on a T4 | **Not run yet.** Only a tiny random model has gone through the pipeline |
| Test-set results and laptop speed | Not measured yet |

## Dev baselines (86 receipts)

| System | Field micro-F1 | Exact receipt | Schema valid |
|---|---|---|---|
| NuExtract-2.0-2B | 60.6 | 3.5 | 98.8 |
| NuExtract-2.0-2B + grammar | 60.2 | 3.5 | 100.0 |
| Qwen2.5-1.5B, 3 examples + grammar | 55.9 | 3.5 | 95.3 |
| Qwen2.5-1.5B, 3 examples | 52.6 | 2.3 | 83.7 |

All are Q4_K_M files run with llama.cpp. NuExtract was never told that `38.636` means 38,636 here, which costs it many amounts. The grammar does not reach 100% on the base model because some replies loop until the token limit.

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

The server handles one request at a time. Set `$env:THREADS` to change the thread count (default 8).

## Reproduce the experiment

Training needs a Kaggle account with an API token in `kaggle.json`, and `pip install kaggle`. Both jobs are private kernels.

```powershell
$env:PYTHONPATH = "."
python kaggle/push.py train --push
python kaggle/push.py evaluate --splits dev,test --runs sft,dpo,sft-continued,sft-f16,dpo-f16,sft-continued-f16 --push
uv run python scripts/report.py --split test
```

Copy the evaluation output's `results/` folder here before the last command. `scripts/build_cord.py` and `scripts/build_synth.py` rebuild the data.

## How it is kept fair

- **Real test data:** 300 [CORD](https://github.com/clovaai/cord) receipts. Repeated texts are removed and near-duplicates never cross splits. Synthetic receipts are used only for training.
- **Preference pairs:** chosen is the correct answer. Rejected is the SFT model's own output that fits the schema but has a wrong value.
- **Control:** SFT-continued sees the same prompts, correct answers and number of steps as DPO.
- **Rule fixed in advance:** DPO "helped" only if the 95% paired bootstrap interval against SFT-continued is above zero.
- **Label noise:** in a check of 50 test receipts, 9 of 713 labelled values were disputable (1.3%). Smaller differences than that mean little.

[SPEC.md](SPEC.md) has the full design and decision rules. [MODEL_CARD.md](MODEL_CARD.md) covers data, limits and licences.
