"""Sample the SFT model on the mining prompts and build preference pairs from its errors."""

import argparse
import random
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dpo_extract.schema import Receipt, dumps
from dpo_extract.score import parse_output, score_doc
from train.common import (
    DATA,
    SEED,
    generate,
    load_for_generation,
    load_tokenizer,
    read_jsonl,
    target,
    write_json,
    write_jsonl,
)

SAMPLES = 4
BATCH = 8
MIN_PAIRS = 500
MAX_PER_PROMPT = 2
MAX_INVALID_SHARE = 0.2
MAX_LENGTH_BIAS = 5.0

Pair = dict[str, Any]


def field_errors(pred: Receipt, gold: Receipt) -> Counter[str]:
    """Count wrong, missing and invented facts per field, as 'field:kind'."""
    s = score_doc(pred, gold)
    errors: Counter[str] = Counter()
    for f in set(s["g"]) | set(s["p"]):
        missed, extra = s["g"][f] - s["tp"][f], s["p"][f] - s["tp"][f]
        wrong = min(missed, extra)
        errors += Counter(
            {f"{f}:wrong": wrong, f"{f}:missing": missed - wrong, f"{f}:invented": extra - wrong}
        )
    return errors


def candidates(
    records: list[dict[str, Any]], samples: list[list[str]], count: Callable[[str], int]
) -> tuple[list[Pair], Counter[str]]:
    """At most two distinct rejects per prompt, wrong-but-valid ones first, plus sample counts."""
    pairs: list[Pair] = []
    totals: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for r, raws in zip(records, samples, strict=True):
        gold, chosen = Receipt.model_validate(r["gold"]), target(r)
        valid, invalid = [], []
        for raw in raws:
            pred, _ = parse_output(raw)
            exact = pred is not None and score_doc(pred, gold)["exact"]
            totals["exact" if exact else "invalid" if pred is None else "wrong"] += 1
            rejected = raw if pred is None else dumps(pred)
            if exact or not rejected.strip() or (r["text"], rejected) in seen:
                continue
            seen.add((r["text"], rejected))
            pair = {"id": r["id"], "source": r["source"], "text": r["text"], "chosen": chosen}
            pair |= {"rejected": rejected, "len_diff": count(rejected) - count(chosen)}
            if pred is None:
                invalid.append(pair | {"kind": "invalid", "errors": {}})
            else:
                valid.append(pair | {"kind": "content", "errors": field_errors(pred, gold)})
        pairs += (valid + invalid)[:MAX_PER_PROMPT]
    return pairs, totals


def balance_length(pairs: list[Pair], floor: int, rng: random.Random) -> list[Pair]:
    """Drop random pairs from the longer or shorter side until the mean difference is small."""
    total, n = sum(p["len_diff"] for p in pairs), len(pairs)
    side = 1 if total > 0 else -1
    removable = [i for i, p in enumerate(pairs) if p["len_diff"] * side > 0]
    rng.shuffle(removable)
    dropped = set()
    while total * side > MAX_LENGTH_BIAS * n and n > floor and removable:
        i = removable.pop()
        dropped.add(i)
        total, n = total - pairs[i]["len_diff"], n - 1
    return [p for i, p in enumerate(pairs) if i not in dropped]


def add_invalid(content: list[Pair], invalid: list[Pair], rng: random.Random) -> list[Pair]:
    """Add invalid rejects up to the share cap, skipping any that would bias the length."""
    pairs, added = list(content), 0
    total = sum(p["len_diff"] for p in content)
    for p in rng.sample(invalid, len(invalid)):
        n, new = len(pairs) + 1, total + p["len_diff"]
        limit = max(MAX_LENGTH_BIAS * n, abs(total))
        if added + 1 <= MAX_INVALID_SHARE * n and abs(new) <= limit:
            pairs.append(p)
            added, total = added + 1, new
    return pairs


def mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_pairs(
    records: list[dict[str, Any]], samples: list[list[str]], count: Callable[[str], int]
) -> tuple[list[Pair], dict[str, Any]]:
    rng = random.Random(SEED)
    found, totals = candidates(records, samples, count)
    content = [p for p in found if p["kind"] == "content"]
    # Balancing never costs the 500-pair rule, and never shrinks a set that already fails it.
    kept = balance_length(content, min(MIN_PAIRS, len(content)), rng)
    pairs = add_invalid(kept, [p for p in found if p["kind"] == "invalid"], rng)
    rng.shuffle(pairs)
    bias = mean([p["len_diff"] for p in pairs])
    n = max(sum(totals.values()), 1)
    stats = {
        "samples": sum(totals.values()),
        "sample_exact_rate": totals["exact"] / n,
        "sample_invalid_rate": totals["invalid"] / n,
        "content_pairs_found": len(content),
        "content_pairs": len(kept),
        "invalid_pairs": len(pairs) - len(kept),
        "pairs_by_source": Counter(p["source"] for p in pairs),
        "errors_by_field": dict(sum((Counter(p["errors"]) for p in kept), Counter()).most_common()),
        "mean_len_diff_before": mean([p["len_diff"] for p in found]),
        "mean_len_diff": bias,
        "rejected_longer": sum(p["len_diff"] > 0 for p in pairs),
        "rejected_shorter": sum(p["len_diff"] < 0 for p in pairs),
        "length_note": "balanced"
        if abs(bias) <= MAX_LENGTH_BIAS
        else f"still biased: more downsampling would leave under {MIN_PAIRS} content pairs",
        "rule_min_pairs": MIN_PAIRS,
        "rule_pass": len(kept) >= MIN_PAIRS,
    }
    return pairs, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, default=DATA)
    args = ap.parse_args()

    from transformers import set_seed

    records = [r | {"source": "cord"} for r in read_jsonl(DATA / "mine.jsonl")]
    records += [r | {"source": "synth"} for r in read_jsonl(DATA / "synth_mine.jsonl")]
    texts = [r["text"] for r in records]
    tok, model = load_tokenizer(), load_for_generation(args.adapter)

    set_seed(SEED)
    start = time.time()
    generate(model, tok, texts[:: max(len(texts) // BATCH, 1)][:BATCH], BATCH, SAMPLES, 1.0)
    projected = (time.time() - start) * len(texts) / min(BATCH, len(texts)) / 60
    print(f"projected mining time: {projected:.1f} min for {len(texts)} prompts", flush=True)

    samples = generate(model, tok, texts, BATCH, SAMPLES, 1.0)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [{"id": r["id"], "samples": s} for r, s in zip(records, samples, strict=True)]
    write_jsonl(args.out / "samples.jsonl", rows)

    pairs, stats = build_pairs(records, samples, lambda s: len(tok(s)["input_ids"]))
    write_jsonl(args.out / "pairs.jsonl", pairs)
    write_json(args.out / "pairs_stats.json", stats)
    verdict = "PASS" if stats["rule_pass"] else "FAIL"
    print(f"{verdict}: {stats['content_pairs']} distinct content pairs, rule needs {MIN_PAIRS}")


if __name__ == "__main__":
    main()
