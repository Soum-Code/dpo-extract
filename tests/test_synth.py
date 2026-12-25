from dpo_extract.schema import Receipt
from scripts.build_cord import unrecoverable
from scripts.build_synth import generate, pool


def test_deterministic():
    assert generate("sft", 30) == generate("sft", 30)


def test_rows_valid_and_recoverable():
    for split in ("sft", "mine"):
        for row in generate(split, 200):
            gold = Receipt.model_validate(row["gold"])
            assert unrecoverable(gold, row["text"]) == []


def test_name_pools_disjoint():
    sft, mine = ({n.casefold() for n in pool(s)} for s in ("sft", "mine"))
    assert sft and mine and not sft & mine
