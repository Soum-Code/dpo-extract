"""Run one GGUF over one split and save raw outputs. Resumes if interrupted.

Run: python scripts/predict.py --model models/x.gguf --name sft --split dev [--no-grammar]
"""

import argparse
import json
from pathlib import Path

from dpo_extract.engine import Engine
from dpo_extract.normalize import parse_amount, parse_quantity
from dpo_extract.prompt import messages
from dpo_extract.schema import ITEM_FIELDS, TOTAL_FIELDS, Receipt, dumps


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pick_shots(n: int) -> list[tuple[str, str]]:
    """Training receipts that together show modifiers, tax and a missing field."""
    rows = [r for r in read(Path("data/sft.jsonl")) if len(r["text"]) < 250]
    rows.sort(key=lambda r: (-sum(bool(i["modifiers"]) for i in r["gold"]["items"]), r["id"]))
    with_tax = [r for r in rows[1:] if r["gold"]["tax"] and r["gold"]["service_charge"]]
    plain = [r for r in rows if r["gold"]["subtotal"] is None]
    chosen = [rows[0], with_tax[0], plain[-1]][:n]
    return [(r["text"], dumps(Receipt.model_validate(r["gold"]))) for r in chosen]


def nuextract_messages(text: str, amount: str = "number") -> list[dict[str, str]]:
    """NuExtract's own prompt format. It was not trained on our rules, only on typed templates."""
    item = {"name": "verbatim-string"} | dict.fromkeys(ITEM_FIELDS[1:], amount)
    item["modifiers"] = [{"name": "verbatim-string", "price": amount}]
    template = {"items": [item]} | dict.fromkeys(TOTAL_FIELDS, amount)
    system = "You are NuExtract, an information extraction tool created by NuMind."
    user = f"# Template:\n{json.dumps(template, indent=4)}\n# Context:\n{text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def convert_text_amounts(raw: str) -> str:
    """Apply our number rules to amounts that NuExtract copied as text. Bad JSON is unchanged."""

    def fix(key: str, value: object) -> object:
        if isinstance(value, dict):
            return {k: fix(k, v) for k, v in value.items()}
        if isinstance(value, list):
            return [fix(key, v) for v in value]
        if isinstance(value, str) and key != "name":
            return (parse_quantity if key == "quantity" else parse_amount)(value)
        return value

    try:
        return json.dumps(fix("", json.loads(raw)), ensure_ascii=False)
    except ValueError:
        return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--nuextract", choices=["number", "verbatim-string"], help="amount type")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = Path(f"results/{a.split}/{a.name}{'' if a.no_grammar else '+grammar'}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read(out)} if out.exists() else set()
    todo = [r for r in read(Path(f"data/{a.split}.jsonl"))[: a.limit] if r["id"] not in done]
    if not todo:
        return
    engine, shots = Engine(a.model, a.threads, a.gpu), pick_shots(a.shots)

    def prompt(text: str) -> list[dict[str, str]]:
        return nuextract_messages(text, a.nuextract) if a.nuextract else messages(text, shots)

    engine.chat(prompt("warm up 1.000"), not a.no_grammar)
    with out.open("a", encoding="utf-8", newline="\n") as f:
        for r in todo:
            o = engine.chat(prompt(r["text"]), not a.no_grammar)
            row = {"id": r["id"], **vars(o)}
            if a.nuextract == "verbatim-string":
                row |= {"raw": convert_text_amounts(o.raw), "model_raw": o.raw}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{out}: {len(todo)} new predictions")


if __name__ == "__main__":
    main()
