"""Greedy dev-set scores for adapters. Usage: --runs sft=path/to/adapter base=base"""

import argparse
from pathlib import Path
from typing import Any

from dpo_extract.schema import Receipt
from dpo_extract.score import summarize
from train.common import (
    DATA,
    generate,
    load_for_generation,
    load_tokenizer,
    read_jsonl,
    write_json,
    write_jsonl,
)


def pick_best(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The run with the highest dev micro-F1 per method. A tie goes to the lower lr."""
    best: dict[str, dict[str, Any]] = {}
    for run in sorted(runs, key=lambda r: (-r["micro_f1"], r["lr"])):
        best.setdefault(run["method"], run)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=ADAPTER")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    records = read_jsonl(DATA / "dev.jsonl")
    golds = [Receipt.model_validate(r["gold"]) for r in records]
    tok = load_tokenizer()
    args.out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        name, adapter = run.split("=", 1)
        model = load_for_generation(adapter)
        raws = [o[0] for o in generate(model, tok, [r["text"] for r in records], batch_size=16)]
        del model
        rows = [{"id": r["id"], "output": o} for r, o in zip(records, raws, strict=True)]
        write_jsonl(args.out / f"{name}.outputs.jsonl", rows)
        metrics = summarize(raws, golds)
        write_json(args.out / f"{name}.json", metrics)
        print(f"{name}: dev micro-F1 {metrics['micro_f1']:.4f}, exact {metrics['exact_match']:.3f}")


if __name__ == "__main__":
    main()
