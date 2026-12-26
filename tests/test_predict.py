import json

from dpo_extract.score import parse_output
from scripts.predict import convert_text_amounts
from tests.test_core import GOLD


def test_text_amounts_become_numbers():
    d = GOLD.model_dump()
    d["total"], d["items"][0]["price"], d["items"][0]["quantity"] = "Rp 14.000", "5.000", "1x"
    got, _ = parse_output(convert_text_amounts(json.dumps(d)))
    assert (got.total, got.items[0].price, got.items[0].quantity) == (14000, 5000, 1)
    assert convert_text_amounts("{broken") == "{broken"


def test_converted_output_can_always_be_written():
    convert_text_amounts(r'{"name": "\ud800"}').encode("utf-8")
