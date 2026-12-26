"""Checks on the committed data and on the CORD label conversion."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dpo_extract.normalize import parse_amount
from dpo_extract.schema import Receipt
from scripts import build_cord
from scripts.build_cord import SIMILAR, Ambiguous, one, shingles, to_receipt, unrecoverable

SPLITS = {
    name: [json.loads(x) for x in Path(f"data/{name}.jsonl").read_text("utf-8").splitlines()]
    for name in ("sft", "mine", "dev", "test")
}


def test_every_label_is_valid_and_recoverable():
    for rows in SPLITS.values():
        for r in rows:
            assert unrecoverable(Receipt.model_validate(r["gold"]), r["text"]) == [], r["id"]


def test_no_receipt_or_near_duplicate_crosses_splits():
    rows = [(name, shingles(r["text"])) for name, rs in SPLITS.items() for r in rs]
    for i, (a, x) in enumerate(rows):
        for b, y in rows[:i]:
            assert a == b or len(x & y) < SIMILAR * len(x | y)


def test_label_conversion():
    gt = {
        "menu": {"nm": "TEA", "cnt": "2x", "price": "10.000", "sub": {"nm": "Ice", "price": "0"}},
        "sub_total": {"tax_price": ["10%", "1.000"], "subtotal_price": ["10,000", "10.000"]},
        "total": {"total_price": "Rp 11.000"},
    }
    r = to_receipt({"gt_parse": gt})
    assert (r.items[0].quantity, r.items[0].modifiers[0].price) == (2, 0)
    assert (r.subtotal, r.tax, r.total, r.cash) == (10000, 1000, 11000, None)
    assert unrecoverable(r, "2x TEA 10.000 Ice 0 1.000 10%") == ["total"]


def test_conflicting_labels_are_dropped():
    with pytest.raises(Ambiguous):
        one(["55,834", "55,800"], parse_amount, "total")


def test_ids_are_unique():
    ids = [r["id"] for rows in SPLITS.values() for r in rows]
    assert len(ids) == len(set(ids))


def test_broken_download_leaves_no_raw_file(tmp_path, monkeypatch):
    def fail(*_, **__):
        raise ConnectionError

    fs = SimpleNamespace(glob=lambda _: ["data/train-0.parquet"], open=fail)
    hub = SimpleNamespace(HfFileSystem=lambda: fs)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(parquet=None))
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", SimpleNamespace())
    monkeypatch.setattr(build_cord, "RAW", tmp_path / "raw.jsonl")
    with pytest.raises(ConnectionError):
        build_cord.download()
    assert not build_cord.RAW.exists()
