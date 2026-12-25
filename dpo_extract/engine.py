"""One llama.cpp model on CPU, used by both the evaluator and the server."""

import json
import threading
import time
from dataclasses import dataclass

from llama_cpp import Llama, LlamaGrammar

from .prompt import messages
from .schema import Receipt

N_CTX = 4096
MAX_TOKENS = 1536


class TooLong(ValueError):
    pass


@dataclass(frozen=True)
class Output:
    raw: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    truncated: bool


class Engine:
    def __init__(self, path: str, threads: int = 8, gpu: bool = False) -> None:
        self.llm = Llama(
            path,
            n_ctx=N_CTX,
            n_threads=threads,
            n_gpu_layers=-1 if gpu else 0,
            seed=0,
            verbose=False,
        )
        schema = json.dumps(Receipt.model_json_schema())
        self.grammar = LlamaGrammar.from_json_schema(schema, verbose=False)
        self.lock = threading.Lock()  # a llama.cpp context serves one request at a time

    def chat(self, msgs: list[dict[str, str]], grammar: bool = True) -> Output:
        # Receipt text must not be able to close the turn and open a new one.
        msgs = [m | {"content": m["content"].replace("<|", "< |")} for m in msgs]
        with self.lock:
            start = time.perf_counter()
            try:
                r = self.llm.create_chat_completion(
                    msgs,
                    temperature=0,
                    max_tokens=MAX_TOKENS,
                    grammar=self.grammar if grammar else None,
                )
            except ValueError as e:
                if "context window" in str(e):
                    raise TooLong("receipt text is too long for the model") from e
                raise
            seconds = time.perf_counter() - start
        choice, usage = r["choices"][0], r["usage"]
        return Output(
            raw=choice["message"]["content"] or "",
            seconds=seconds,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            truncated=choice["finish_reason"] == "length",
        )

    def extract(self, text: str) -> Output:
        return self.chat(messages(text))
