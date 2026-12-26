"""Build the real splits from CORD v2 annotations (no images are downloaded).

Run: python scripts/build_cord.py
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

from dpo_extract.normalize import parse_amount, parse_quantity
from dpo_extract.schema import Item, Modifier, Receipt

REPO = "datasets/naver-clova-ix/cord-v2"
RAW = Path("data/raw/cord_v2_gt.jsonl")
SIZES = {"sft": 300, "mine": 160, "dev": 86}  # everything left is the test split
SEED = 42
SIMILAR = 0.7


class Ambiguous(Exception):
    pass


def download() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    part = RAW.with_suffix(".part")  # renamed at the end, so a broken download is never used
    with part.open("w", encoding="utf-8") as out:
        for path in sorted(fs.glob(f"{REPO}/**/*.parquet")):
            split = path.split("/")[-1].split("-")[0]
            with fs.open(path, block_size=2**20) as f:
                column = pq.ParquetFile(f).read(columns=["ground_truth"])["ground_truth"]
            for gt in column.to_pylist():
                row = {"split": split, "gt": json.loads(gt)}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    part.replace(RAW)


def ocr_text(gt: dict) -> str:
    """Annotated words in reading order: rows top to bottom, words left to right."""
    rows: dict[int, list] = {}
    for line in gt["valid_line"]:
        for w in line["words"]:
            if w["text"].strip():
                rows.setdefault(w["row_id"], []).append(
                    (w["quad"]["x1"], w["quad"]["y1"], w["text"])
                )
    ordered = sorted(rows.values(), key=lambda r: sum(w[1] for w in r) / len(r))
    return "\n".join(" ".join(w[2] for w in sorted(r)) for r in ordered)


def one(value, parse, what: str):
    """Parse a label. Repeated labels must agree, and unreadable ones are ambiguous."""
    if value is None:
        return None
    values = value if isinstance(value, list) else [value]
    # A bare percentage is a rate, not an amount: the prompt defines it as null.
    values = [v for v in values if "%" not in v or parse is not parse_amount]
    parsed = {parse(v) for v in values}
    if len(parsed) > 1 or None in parsed:
        raise Ambiguous(what)
    return parsed.pop() if parsed else None


def name(value) -> str:
    if not isinstance(value, str) or not re.search(r"\w", value):
        raise Ambiguous("name")
    return " ".join(value.split())


def as_list(value) -> list:
    return [] if value is None else value if isinstance(value, list) else [value]


def to_receipt(gt: dict) -> Receipt:
    p = gt["gt_parse"]
    sub, tot = p.get("sub_total") or {}, p.get("total") or {}
    if "void_menu" in p or not isinstance(sub, dict) or not isinstance(tot, dict):
        raise Ambiguous("structure")
    if "total_price" not in tot:
        raise Ambiguous("no labelled total")
    items = []
    for m in as_list(p.get("menu")):
        mods = [
            Modifier(name=name(s.get("nm")), price=one(s.get("price"), parse_amount, "price"))
            for s in as_list(m.get("sub"))
        ]
        items.append(
            Item(
                name=name(m.get("nm")),
                quantity=one(m.get("cnt"), parse_quantity, "quantity"),
                unit_price=one(m.get("unitprice"), parse_amount, "unit_price"),
                discount=one(m.get("discountprice"), parse_amount, "item discount"),
                price=one(m.get("price"), parse_amount, "price"),
                modifiers=mods,
            )
        )
    if not items:
        raise Ambiguous("no items")

    def amount(section, key):
        return one(section.get(key), parse_amount, key)

    return Receipt(
        items=items,
        subtotal=amount(sub, "subtotal_price"),
        discount=amount(sub, "discount_price"),
        service_charge=amount(sub, "service_price"),
        tax=amount(sub, "tax_price"),
        total=amount(tot, "total_price"),
        cash=amount(tot, "cashprice"),
        change=amount(tot, "changeprice"),
        card=amount(tot, "creditcardprice"),
        e_money=amount(tot, "emoneyprice"),
    )


def unrecoverable(r: Receipt, text: str) -> list[str]:
    """Gold values that cannot be found in the text. Training on them would reward invention."""
    tokens = text.split()
    spans = {" ".join(tokens[i : i + n]) for n in (1, 2, 3) for i in range(len(tokens))}
    numbers = {parse_amount(s) for s in spans} | {parse_quantity(s) for s in spans}
    numbers |= {parse_amount(x) for x in re.findall(r"\d[\d.,]*", text)}
    missing = [f for f in type(r).model_fields if f != "items" and getattr(r, f) is not None]
    missing = [f for f in missing if getattr(r, f) not in numbers]
    words = set(tokens)
    for it in r.items:
        missing += ["name" for x in [it, *it.modifiers] if not set(x.name.split()) <= words]
        values = [
            it.quantity,
            it.unit_price,
            it.discount,
            it.price,
            *(m.price for m in it.modifiers),
        ]
        missing += ["item value" for v in values if v is not None and v not in numbers]
    return missing


def shingles(text: str) -> set[str]:
    s = re.sub(r"\W+", "", text.casefold())
    return {s[i : i + 4] for i in range(max(1, len(s) - 3))}


def groups(texts: list[str]) -> list[int]:
    """Union-find over Jaccard similarity, so near-duplicates always share a split."""
    sh = [shingles(t) for t in texts]
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(texts)):
        for j in range(i):
            if len(sh[i] & sh[j]) >= SIMILAR * len(sh[i] | sh[j]):
                parent[root(i)] = root(j)
    return [root(i) for i in range(len(texts))]


def main() -> None:
    if not RAW.exists():
        download()
    dropped, rows, seen = Counter(), [], set()
    with RAW.open(encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    index: Counter = Counter()
    for r in raw:
        rid = f"{r['split']}-{index[r['split']]}"  # row number in the split, across all its files
        index[r["split"]] += 1
        text = ocr_text(r["gt"])
        key = re.sub(r"\W+", "", text.casefold())
        if key in seen:
            dropped["duplicate text"] += 1
            continue
        try:
            gold = to_receipt(r["gt"])
        except Ambiguous as e:
            dropped[f"ambiguous: {e}"] += 1
            continue
        if unrecoverable(gold, text):
            dropped["value not in text"] += 1
            continue
        seen.add(key)
        rows.append({"id": rid, "text": text, "gold": gold.model_dump()})

    by_group: dict[int, list] = {}
    for row, g in zip(rows, groups([r["text"] for r in rows]), strict=True):
        by_group.setdefault(g, []).append(row)
    order = list(by_group.values())
    random.Random(SEED).shuffle(order)
    order.sort(key=len, reverse=True)  # big groups go to training, never to test
    splits: dict[str, list] = {k: [] for k in (*SIZES, "test")}
    big, single = [g for g in order if len(g) > 1], [g for g in order if len(g) == 1]
    for g in big:
        splits["sft"] += g
    for g in single:
        split = next((s for s, n in SIZES.items() if len(splits[s]) < n), "test")
        splits[split] += g
    for split, items in splits.items():
        with Path(f"data/{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in items)
    stats = {
        "raw": len(raw),
        "kept": len(rows),
        "dropped": dict(dropped.most_common()),
        "near_duplicate_groups": len(big),
        "splits": {k: len(v) for k, v in splits.items()},
    }
    Path("data/cord_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
