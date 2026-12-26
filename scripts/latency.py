"""Measure CPU speed of one GGUF on fixed dev receipts. Close other heavy programs first.

Run: python scripts/latency.py --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf
"""

import argparse
import json
import platform
from pathlib import Path

import llama_cpp
import numpy as np

from dpo_extract.engine import Engine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    with Path("data/dev.jsonl").open(encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f][: a.n]
    engine = Engine(a.model, a.threads)
    # Not a measured receipt: llama.cpp would reuse its prompt. Caches only the system prompt.
    engine.extract("warm up 1.000")
    outs = [engine.extract(t) for t in texts]
    seconds = np.array([o.seconds for o in outs])
    result = {
        "model": Path(a.model).name,
        "cpu": platform.processor(),
        "threads": a.threads,
        "receipts": len(outs),
        "llama_cpp_python": llama_cpp.__version__,
        "p50_seconds": round(float(np.percentile(seconds, 50)), 2),
        "p95_seconds": round(float(np.percentile(seconds, 95)), 2),
        # Includes prompt reading, so it is lower than pure generation speed.
        "output_tokens_per_second": round(
            sum(o.completion_tokens for o in outs) / seconds.sum(), 1
        ),
    }
    out = Path(f"results/latency-{Path(a.model).stem}.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
