"""Score every saved prediction file for a split and write results/<split>.json and .md.

Run: python scripts/report.py --split test
"""

import argparse
import json
from pathlib import Path

from dpo_extract.normalize import norm_name
from dpo_extract.schema import Receipt
from dpo_extract.score import paired_bootstrap, summarize

COLUMNS = {
    "micro_f1": "Micro-F1",
    "macro_f1": "Macro-F1",
    "exact_match": "Exact receipt",
    "invented_rate": "Invented",
    "json_parse_rate": "Parses",
    "schema_valid_rate": "Schema valid",
}
# (a, b): the interval is for a minus b. The first pair is the pre-declared DPO decision.
PAIRS = [
    ("dpo+grammar", "sft-continued+grammar"),
    ("dpo+grammar", "sft+grammar"),
    ("sft-continued+grammar", "sft+grammar"),
    ("sft+grammar", "base-3shot+grammar"),
    ("sft+grammar", "nuextract-text"),
    ("base-3shot+grammar", "base-3shot"),
    ("sft+grammar", "sft"),
    ("dpo+grammar", "dpo"),
    ("sft+grammar", "sft-f16+grammar"),
    ("dpo+grammar", "dpo-f16+grammar"),
    ("sft-continued+grammar", "sft-continued-f16+grammar"),
    # Added after the test scores were seen: is the first comparison an effect of quantising?
    ("dpo-f16+grammar", "sft-continued-f16+grammar"),
]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def seen_before(rows: list[dict]) -> set[int]:
    """Rows whose item names and total also occur in a training receipt."""

    def key(r: dict) -> tuple:
        return (*sorted(norm_name(i["name"]) for i in r["gold"]["items"]), r["gold"]["total"])

    known = {key(r) for s in ("sft", "mine") for r in read(Path(f"data/{s}.jsonl"))}
    return {i for i, r in enumerate(rows) if key(r) in known}


def verdict(d: dict) -> str:
    return "better" if d["lo"] > 0 else "worse" if d["hi"] < 0 else "no clear difference"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    split = ap.parse_args().split
    rows = read(Path(f"data/{split}.jsonl"))
    golds = [Receipt.model_validate(r["gold"]) for r in rows]
    systems = {}
    for path in sorted(Path(f"results/{split}").glob("*.jsonl")):
        preds = read(path)
        if [p["id"] for p in preds] != [r["id"] for r in rows]:
            raise SystemExit(f"{path} does not match data/{split}.jsonl row for row")
        systems[path.stem] = summarize([p["raw"] for p in preds], golds)
    order = sorted(systems, key=lambda s: -systems[s]["micro_f1"])
    lines = ["| System | " + " | ".join(COLUMNS.values()) + " |", "|---" * 7 + "|"]
    for s in order:
        cells = " | ".join(f"{100 * systems[s][k]:.1f}" for k in COLUMNS)
        lines.append(f"| {s} | {cells} |")
    lines += [
        "",
        "| Comparison (micro-F1) | Difference | 95% interval | Result |",
        "|---" * 4 + "|",
    ]
    deltas, seen = {}, seen_before(rows)
    for a, b in PAIRS:
        if a in systems and b in systems:
            d = paired_bootstrap(systems[a]["doc_counts"], systems[b]["doc_counts"])
            new = [
                [c for i, c in enumerate(systems[s]["doc_counts"]) if i not in seen] for s in (a, b)
            ]
            unseen = paired_bootstrap(*new)
            deltas[f"{a} - {b}"] = d | {"verdict": verdict(d), "without_seen": unseen}
            nums = [f"{100 * d[k]:+.1f}" for k in ("delta", "lo", "hi")]
            lines.append(f"| {a} minus {b} | {nums[0]} | {nums[1]} to {nums[2]} | {verdict(d)} |")
    lines += ["", f"{len(seen)} receipts repeat the items and total of a training receipt."]
    lines += [
        "",
        "Invented covers receipt-level totals only. Unreadable answers count as inventing nothing,"
        " so a low rate means little when few answers are valid.",
    ]
    out = {
        "split": split,
        "n": len(rows),
        "seen_before": len(seen),
        "systems": systems,
        "comparisons": deltas,
    }
    Path(f"results/{split}.json").write_text(json.dumps(out) + "\n", encoding="utf-8")
    Path(f"results/{split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
