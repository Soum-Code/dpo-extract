"""QLoRA SFT on the real and synthetic SFT splits."""

import argparse
from pathlib import Path

from dpo_extract.prompt import messages
from train.common import (
    DATA,
    MAX_TOKENS,
    SEED,
    adapter_weights,
    answer,
    count_tokens,
    load_base,
    load_tokenizer,
    read_jsonl,
    target,
    train_and_save,
    trainer_args,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(SEED)
    tok = load_tokenizer()
    records = read_jsonl(DATA / "sft.jsonl") + read_jsonl(DATA / "synth_sft.jsonl")
    rows = [
        {"prompt": messages(r["text"]), "completion": answer(target(r))}
        for r in records
        if count_tokens(tok, r["text"], target(r)) <= MAX_TOKENS
    ]
    dropped = len(records) - len(rows)
    print(f"{len(rows)} training examples, dropped {dropped} over {MAX_TOKENS} tokens")

    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(load_base(four_bit=True), lora)
    initial = adapter_weights(model)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**trainer_args(args.ckpt, lr=2e-4, epochs=2, batch=4, accumulation=4)),
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
    )
    info = {"method": "sft", "lr": 2e-4, "examples": len(rows), "dropped": dropped}
    train_and_save(trainer, initial, args.out, info)


if __name__ == "__main__":
    main()
