import pytest
from fastapi.testclient import TestClient

from dpo_extract import server
from dpo_extract.engine import Output, TooLong
from tests.test_core import GOLD, dumps


class FakeEngine:
    def __init__(self, *_):
        pass

    def extract(self, text):
        if text == "long":
            raise TooLong("too long")
        raw = dumps(GOLD)
        return Output(raw[:9] if text == "cut" else raw, 0.1, 5, 7, text == "cut")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "Engine", FakeEngine)
    monkeypatch.setenv("MODEL_PATH", "unused")
    with TestClient(server.app) as c:
        yield c


def test_extract(client):
    r = client.post("/extract", json={"text": "TEA 5.000"})
    assert r.status_code == 200
    assert r.json()["receipt"] == GOLD.model_dump()


@pytest.mark.parametrize(
    ("text", "code"), [("", 422), ("  ", 422), ("x" * 4001, 422), ("long", 413), ("cut", 502)]
)
def test_errors(client, text, code):
    assert client.post("/extract", json={"text": text}).status_code == code


@pytest.mark.parametrize("body", [r'{"text": "\ud800 TEA"}', '{"text": NaN}'])
def test_input_that_cannot_be_echoed_is_422(client, body):
    r = client.post("/extract", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "text"]
