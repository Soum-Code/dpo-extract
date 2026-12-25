"""Field-level scoring.

Each non-null value is one fact. TP = facts that match, P = predicted facts, G = gold facts,
so F1 = 2*TP / (P + G). Items are paired one-to-one to maximise matched facts.
An output that is not usable JSON for the schema scores as an empty prediction.
"""

import json
import re
from collections import Counter

import numpy as np
from pydantic import ValidationError
from scipy.optimize import linear_sum_assignment

from .normalize import norm_name
from .schema import ITEM_FIELDS, TOTAL_FIELDS, Receipt

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse_output(raw: str) -> tuple[Receipt | None, bool]:
    """Return (receipt or None, whether the raw text itself was valid JSON)."""
    try:
        json.loads(raw)
        strict = True
    except (ValueError, RecursionError):
        strict = False
    fenced = _FENCE.match(raw)
    try:
        return Receipt.model_validate_json(fenced.group(1) if fenced else raw), strict
    except ValidationError:
        return None, strict


def _same(field: str, a, b) -> bool:
    if a is None or b is None:
        return False
    if field == "name":
        return norm_name(a) == norm_name(b)
    # Comparing, unlike a - b, cannot overflow when a model repeats digits past the float range.
    return b - 0.005 < a < b + 0.005


def _pair(pred: list, gold: list, value) -> list[tuple[int, int]]:
    if not pred or not gold:
        return []
    # The small position term only breaks ties, so repeated items pair in order.
    m = np.array(
        [[value(p, g) - 1e-6 * abs(i - j) for j, g in enumerate(gold)] for i, p in enumerate(pred)]
    )
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(-m), strict=True)]


def _mod_hits(p, g) -> int:
    return _same("name", p.name, g.name) + _same("price", p.price, g.price)


def _item_hits(p, g) -> int:
    own = sum(_same(f, getattr(p, f), getattr(g, f)) for f in ITEM_FIELDS)
    pairs = _pair(p.modifiers, g.modifiers, _mod_hits)
    return own + sum(_mod_hits(p.modifiers[i], g.modifiers[j]) for i, j in pairs)


def _facts(r: Receipt) -> Counter:
    c = Counter(f for f in TOTAL_FIELDS if getattr(r, f) is not None)
    for it in r.items:
        c.update(f"items.{f}" for f in ITEM_FIELDS if getattr(it, f) is not None)
        for m in it.modifiers:
            c.update(f"modifiers.{f}" for f in ("name", "price") if getattr(m, f) is not None)
    return c


def score_doc(pred: Receipt | None, gold: Receipt) -> dict:
    """Counts for one document: tp, p and g per field, plus invented values and exact match."""
    g = _facts(gold)
    out = {"tp": Counter(), "p": Counter(), "g": g, "invented": 0, "null_slots": 0, "exact": False}
    out["null_slots"] = sum(getattr(gold, f) is None for f in TOTAL_FIELDS)
    if pred is None:
        return out
    out["p"] = _facts(pred)
    tp = out["tp"]
    for f in TOTAL_FIELDS:
        a, b = getattr(pred, f), getattr(gold, f)
        tp[f] += _same(f, a, b)
        out["invented"] += b is None and a is not None
    for i, j in _pair(pred.items, gold.items, _item_hits):
        a, b = pred.items[i], gold.items[j]
        for f in ITEM_FIELDS:
            tp[f"items.{f}"] += _same(f, getattr(a, f), getattr(b, f))
        for k, m in _pair(a.modifiers, b.modifiers, _mod_hits):
            for f in ("name", "price"):
                x, y = getattr(a.modifiers[k], f), getattr(b.modifiers[m], f)
                tp[f"modifiers.{f}"] += _same(f, x, y)
    out["exact"] = sum(tp.values()) == sum(out["p"].values()) == sum(g.values())
    return out


def _f1(tp: float, p: float, g: float) -> float:
    return 2 * tp / (p + g) if p + g else 1.0


def summarize(raws: list[str], golds: list[Receipt]) -> dict:
    parsed = [parse_output(r) for r in raws]
    docs = [score_doc(p, g) for (p, _), g in zip(parsed, golds, strict=True)]
    tot = {k: sum((d[k] for d in docs), Counter()) for k in ("tp", "p", "g")}
    fields = sorted(set(tot["p"]) | set(tot["g"]))
    per_field = {f: _f1(tot["tp"][f], tot["p"][f], tot["g"][f]) for f in fields}
    n = len(docs)
    return {
        "n": n,
        "micro_f1": _f1(*(sum(tot[k].values()) for k in ("tp", "p", "g"))),
        "macro_f1": sum(per_field.values()) / len(per_field),
        "exact_match": sum(d["exact"] for d in docs) / n,
        "invented_rate": sum(d["invented"] for d in docs) / sum(d["null_slots"] for d in docs),
        "json_parse_rate": sum(s for _, s in parsed) / n,
        "schema_valid_rate": sum(p is not None for p, _ in parsed) / n,
        "per_field_f1": per_field,
        "doc_counts": [[sum(d[k].values()) for k in ("tp", "p", "g")] for d in docs],
    }


def paired_bootstrap(a: list, b: list, n: int = 10_000, seed: int = 0) -> dict:
    """Micro-F1 of a minus b, resampling documents. Inputs are doc_counts lists."""
    a, b = np.array(a, float), np.array(b, float)
    if a.shape != b.shape:
        raise ValueError("both systems must be scored on the same documents")
    idx = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))

    def f1(x):
        tp, p, g = np.moveaxis(x[idx].sum(1), -1, 0)
        return 2 * tp / (p + g)

    lo, hi = np.percentile(f1(a) - f1(b), [2.5, 97.5])
    return {"delta": _f1(*a.sum(0)) - _f1(*b.sum(0)), "lo": float(lo), "hi": float(hi)}
