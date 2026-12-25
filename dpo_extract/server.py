"""Local extraction API.

Run: $env:MODEL_PATH="models/dpo-q4_k_m.gguf"; python -m uvicorn dpo_extract.server:app
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from .engine import Engine, TooLong
from .schema import Receipt
from .score import parse_output


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = Engine(os.environ["MODEL_PATH"], int(os.environ.get("THREADS", "8")))
    yield


app = FastAPI(title="DPO-Extract", lifespan=lifespan)


class ExtractRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class ExtractResponse(BaseModel):
    receipt: Receipt
    seconds: float
    completion_tokens: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract")
def extract(body: ExtractRequest, request: Request) -> ExtractResponse:
    try:
        out = request.app.state.engine.extract(body.text)
    except TooLong as e:
        raise HTTPException(413, str(e)) from e
    receipt, _ = parse_output(out.raw)
    if receipt is None:
        why = "ran out of output tokens" if out.truncated else "broke the schema"
        raise HTTPException(502, f"model output {why}")
    return ExtractResponse(
        receipt=receipt, seconds=out.seconds, completion_tokens=out.completion_tokens
    )
