"""Local extraction API.

Run: $env:MODEL_PATH = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
     uv run uvicorn dpo_extract.server:app
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from .engine import Engine, TooLong
from .schema import Receipt
from .score import parse_output


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = Engine(os.environ["MODEL_PATH"], int(os.environ.get("THREADS", "8")))
    yield


app = FastAPI(title="DPO-Extract", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    # The default reply echoes the input, which fails to encode for a lone surrogate or NaN.
    detail = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


class ExtractRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class ExtractResponse(BaseModel):
    receipt: Receipt
    seconds: float
    completion_tokens: int


@app.get("/health")
async def health() -> dict[str, str]:
    # async: a sync route would wait for a worker thread behind queued extractions.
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
