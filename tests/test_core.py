import json

import pytest

from dpo_extract.normalize import parse_amount, parse_quantity
from dpo_extract.schema import Item, Modifier, Receipt, dumps
from dpo_extract.score import paired_bootstrap, parse_output, score_doc, summarize


def item(name, price=None, mods=(), **kw):
    base = {"quantity": None, "unit_price": None, "discount": None}
    return Item(name=name, price=price, modifiers=list(mods), **base | kw)


def receipt(items=(), **kw):
    keys = [f for f in Receipt.model_fields if f != "items"]
    return Receipt(items=list(items), **dict.fromkeys(keys) | kw)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("60.000", 60000), ("24,000", 24000), ("Rp.56.000", 56000), ("@11000", 11000),
        ("9.500,00", 9500), ("63,000.00", 63000), ("48982.68", 48982.68), ("9,817.8", 9817.8),
        ("-2 600", 2600), ("1,400 -", 1400), ("(0)", 0), ("0.00", 0), ("[145,900]", 145900),
        ("1,555,200", 1555200), ("10%", None), ("10.000%", None), ("abc", None), ("1.2.3", None),
    ],
)  # fmt: skip
def test_parse_amount(text, want):
    assert parse_amount(text) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [("1X", 1), ("1 x", 1), ("1.00xITEMs", 1), ("(2", 2), ("0.5", 0.5), ("x3", 3), ("abc", None)],
)
def test_parse_quantity(text, want):
    assert parse_quantity(text) == want


GOLD = receipt(
    [item("TEA", 5000), item("RICE", 9000, [Modifier(name="Egg", price=0)])], total=14000
)


def counts(pred, gold=GOLD):
    s = score_doc(pred, gold)
    return tuple(sum(s[k].values()) for k in ("tp", "p", "g"))


def test_perfect_and_reordered_items():
    assert counts(GOLD) == (7, 7, 7)
    swapped = GOLD.model_copy(update={"items": GOLD.items[::-1]})
    assert counts(swapped) == (7, 7, 7)
    assert score_doc(swapped, GOLD)["exact"]


def test_missing_extra_and_empty():
    assert counts(GOLD.model_copy(update={"items": GOLD.items[:1]})) == (3, 3, 7)
    assert counts(GOLD.model_copy(update={"items": [*GOLD.items, item("X", 1)]})) == (7, 9, 7)
    assert counts(None) == (0, 0, 7)


def test_wrong_value_is_both_false_positive_and_false_negative():
    assert counts(GOLD.model_copy(update={"total": 1})) == (6, 7, 7)


def test_huge_number_against_decimal_gold_is_wrong_not_a_crash():
    pred, _ = parse_output(dumps(receipt(total=1)).replace('"total":1', '"total":' + "9" * 400))
    assert pred is not None
    s = score_doc(pred, receipt(total=48982.68))
    assert (s["tp"]["total"], s["p"]["total"], s["g"]["total"]) == (0, 1, 1)


def test_invented_value():
    s = score_doc(GOLD.model_copy(update={"tax": 0}), GOLD)
    assert (s["invented"], s["null_slots"], s["exact"]) == (1, 8, False)


def test_modifier_on_wrong_item_is_penalised():
    a, b = GOLD.items
    moved = [
        a.model_copy(update={"modifiers": b.modifiers}),
        b.model_copy(update={"modifiers": []}),
    ]
    assert counts(GOLD.model_copy(update={"items": moved})) == (5, 7, 7)


def test_duplicate_items_pair_in_order():
    g = receipt([item("A", 1, quantity=1), item("A", 1, quantity=1)])
    assert counts(g, g) == (6, 6, 6)


def test_parse_output():
    raw = dumps(GOLD)
    assert parse_output(raw) == (GOLD, True)
    assert parse_output(f"```json\n{raw}\n```") == (GOLD, False)
    assert parse_output(raw[:-5]) == (None, False)
    assert parse_output("{}") == (None, True)
    d = json.loads(raw)
    assert parse_output(json.dumps(d | {"extra": 1}))[0] is None
    assert parse_output(json.dumps(d | {"total": "14000"}))[0] is None


def test_summary_and_bootstrap():
    good = summarize([dumps(GOLD)] * 4, [GOLD] * 4)
    bad = summarize(["oops"] * 4, [GOLD] * 4)
    assert (good["micro_f1"], good["macro_f1"], good["exact_match"]) == (1, 1, 1)
    assert (bad["micro_f1"], bad["schema_valid_rate"]) == (0, 0)
    d = paired_bootstrap(good["doc_counts"], bad["doc_counts"], n=100)
    assert d == {"delta": 1, "lo": 1, "hi": 1}
    assert paired_bootstrap(good["doc_counts"], good["doc_counts"], n=100)["hi"] == 0
    with pytest.raises(ValueError):
        paired_bootstrap(good["doc_counts"], bad["doc_counts"][:2])


def test_bootstrap_is_paired_and_covers_95_percent():
    right, wrong = [1, 1, 1], [0, 1, 1]
    a, b = [wrong] * 20 + [right] * 80, [right] * 100
    same = paired_bootstrap(a, a)
    assert (same["lo"], same["hi"]) == (0, 0)
    # The number of wrong documents is Binomial(100, 0.2), whose 95% range is 12 to 28.
    d = paired_bootstrap(a, b)
    assert (d["lo"], d["hi"]) == pytest.approx((-0.28, -0.12), abs=0.011)
