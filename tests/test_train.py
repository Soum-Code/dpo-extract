import random
import subprocess
import sys

from dpo_extract.schema import Receipt, dumps
from train.dev_eval import pick_best
from train.mine import MIN_PAIRS, add_invalid, balance_length, build_pairs, candidates

EMPTY = dict.fromkeys(f for f in Receipt.model_fields if f != "items") | {"items": []}


def record(i: int, **gold) -> dict:
    return {"id": str(i), "source": "cord", "text": f"r{i}", "gold": EMPTY | gold}


def out(**fields) -> str:
    return dumps(Receipt.model_validate(EMPTY | fields))


def pair(diff: int, kind: str = "content") -> dict:
    return {"len_diff": diff, "kind": kind}


def test_import_needs_no_torch():
    code = "import sys, train.mine, train.dev_eval; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_candidates_keep_two_distinct_wrong_facts_and_reserialise():
    spaced = out(total=2).replace(":", ": ")
    raws = [out(total=1), spaced, out(total=2), out(total=1, tax=3), out(total=4), "broken"]
    pairs, totals = candidates([record(0, total=1)], [raws], len)
    assert [p["rejected"] for p in pairs] == [out(total=2), out(total=1, tax=3)]
    assert all(p["chosen"] == out(total=1) for p in pairs)
    assert [p["errors"] for p in pairs] == [{"total:wrong": 1}, {"tax:invented": 1}]
    assert totals == {"exact": 1, "wrong": 4, "invalid": 1}


def test_invalid_rejects_fill_free_slots_only():
    pairs, _ = candidates([record(0, total=1)], [["bad", out(total=2), "worse", " "]], len)
    assert [p["kind"] for p in pairs] == ["content", "invalid"]


def test_invalid_share_is_capped():
    pairs = add_invalid([pair(0)] * 80, [pair(0, "invalid")] * 50, random.Random(0))
    assert (len(pairs), sum(p["kind"] == "invalid" for p in pairs)) == (100, 20)


def test_invalid_rejects_cannot_bias_length():
    pairs = add_invalid([pair(0)] * 80, [pair(900, "invalid")] * 50, random.Random(0))
    assert len(pairs) == 80


def test_balance_removes_only_the_dominant_side():
    for sign in (1, -1):
        pairs = [pair(-20 * sign)] * 600 + [pair(10 * sign)] * 200
        kept = balance_length(pairs, 300, random.Random(0))
        assert sum(p["len_diff"] == 10 * sign for p in kept) == 200
        assert 300 < len(kept) < 800
        assert abs(sum(p["len_diff"] for p in kept)) <= 5 * len(kept)


def test_balance_stops_at_the_floor():
    assert len(balance_length([pair(-20)] * 600, 500, random.Random(0))) == 500


def test_build_pairs_applies_the_count_rule():
    records = [record(i, total=1) for i in range(MIN_PAIRS)]
    pairs, stats = build_pairs(records, [[out(total=2)]] * MIN_PAIRS, len)
    assert stats["rule_pass"] and len(pairs) == MIN_PAIRS and stats["length_note"] == "balanced"
    _, stats = build_pairs(records[1:], [[out(total=2)]] * (MIN_PAIRS - 1), len)
    assert not stats["rule_pass"]


def test_pick_best_per_method_with_lower_lr_on_tie():
    rows = [("dpo", 5e-5, 0.8), ("dpo", 1e-5, 0.8), ("sft", 1e-5, 0.7), ("sft", 5e-5, 0.9)]
    best = pick_best([{"method": m, "lr": lr, "micro_f1": f} for m, lr, f in rows])
    assert (best["dpo"]["lr"], best["sft"]["lr"]) == (1e-5, 5e-5)
