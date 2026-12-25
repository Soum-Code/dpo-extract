"""Paths, data, model loading and the training loop shared by the stages.

DPO_MODEL and DPO_DATA exist for local dry runs. Without CUDA everything runs in float32
and without 4-bit quantisation.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dpo_extract.prompt import messages
from dpo_extract.schema import Receipt, dumps

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DPO_DATA", ROOT / "data"))
MODEL = os.environ.get("DPO_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
REVISION = "main" if "DPO_MODEL" in os.environ else "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MAX_TOKENS = 2048
MAX_NEW_TOKENS = 1024
SEED = 42


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def target(record: dict[str, Any]) -> str:
    return dumps(Receipt.model_validate(record["gold"]))


def answer(text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": text}]


def load_tokenizer() -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def count_tokens(tok: PreTrainedTokenizerBase, text: str, completion: str) -> int:
    chat = tok.apply_chat_template(messages(text) + answer(completion), tokenize=False)
    return len(tok(chat)["input_ids"])


def load_base(four_bit: bool) -> PreTrainedModel:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    cuda = torch.cuda.is_available()
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
    )
    return AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.float16 if cuda else torch.float32,
        quantization_config=quant if four_bit and cuda else None,
        device_map={"": 0} if cuda else None,
    )


def load_for_generation(adapter: str) -> PreTrainedModel:
    """Merged half-precision model, the same weights the GGUF export starts from."""
    from peft import PeftModel

    model = load_base(four_bit=False)
    if adapter != "base":
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def generate(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    texts: list[str],
    batch_size: int,
    samples: int = 1,
    temperature: float | None = None,
) -> list[list[str]]:
    """Completions per text. Greedy when temperature is None."""
    from transformers import GenerationConfig

    # Replaces Qwen's defaults: its repetition_penalty of 1.1 corrupts repeated JSON keys.
    model.generation_config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=temperature is not None,
        temperature=temperature,
        top_k=0 if temperature is not None else None,
        num_return_sequences=samples,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    out: list[list[str]] = [[] for _ in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        chats = [
            tok.apply_chat_template(messages(texts[i]), tokenize=False, add_generation_prompt=True)
            for i in idx
        ]
        enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
        ids = model.generate(**enc)[:, enc["input_ids"].shape[1] :]
        decoded = tok.batch_decode(ids, skip_special_tokens=True)
        for k, i in enumerate(idx):
            out[i] = decoded[k * samples : (k + 1) * samples]
        print(f"generated {start + len(idx)}/{len(order)} prompts", flush=True)
    return out


def trainer_args(ckpt: str, lr: float, epochs: int, batch: int, accumulation: int) -> dict:
    import torch

    cuda = torch.cuda.is_available()
    return {
        "output_dir": ckpt,
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_checkpointing": True,
        "fp16": cuda,
        "bf16": False,
        "use_cpu": not cuda,
        "max_length": None,
        "logging_steps": 5,
        "save_steps": 50,
        "save_total_limit": 2,
        "seed": SEED,
        "report_to": "none",
    }


def adapter_weights(model: PeftModel) -> dict[str, Any]:
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def train_and_save(
    trainer: Trainer, initial: dict[str, Any], out: Path, info: dict[str, Any]
) -> None:
    """Train, resuming from the last checkpoint, then write the adapter and train.json."""
    import torch
    from transformers.trainer_utils import get_last_checkpoint

    # TRL casts QLoRA adapters to bfloat16, which rounds them and which the fp16 GradScaler
    # cannot unscale. Put the exact float32 weights back before the optimiser is created.
    for name, param in trainer.model.named_parameters():
        if name in initial:
            param.data = initial[name]

    ckpt = trainer.args.output_dir
    start = time.time()
    trainer.train(resume_from_checkpoint=get_last_checkpoint(ckpt) if Path(ckpt).exists() else None)
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out, selected_adapters=["default"])
    peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else None
    scaler = trainer.accelerator.scaler
    info |= {
        # Halves on every step skipped for overflow, so equal steps can mean unequal updates.
        "final_loss_scale": scaler.get_scale() if scaler else None,
        "steps": trainer.state.global_step,
        "seconds": round(time.time() - start),
        "peak_vram_gib": peak,
        "log": trainer.state.log_history,
    }
    write_json(out / "train.json", info)
    print(f"{out.name}: {info['steps']} steps, {info['seconds']} s, peak VRAM {peak} GiB")
