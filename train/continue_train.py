"""Continue the SFT adapter on the mined pairs, with DPO or with more SFT on the chosen answers.

Both methods see the same prompts and chosen answers in file order (already shuffled by mine.py),
with the same batch size and number of optimiser steps.
"""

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
    train_and_save,
    trainer_args,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", choices=["dpo", "sft"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--adapter", required=True, help="the SFT adapter to continue")
    ap.add_argument("--pairs", type=Path, default=DATA / "pairs.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import set_seed
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    set_seed(SEED)
    tok = load_tokenizer()
    pairs = read_jsonl(args.pairs)
    # The same filter for both methods, so SFT drops a pair whose rejected side is too long.
    kept = [
        p
        for p in pairs
        if max(count_tokens(tok, p["text"], p[k]) for k in ("chosen", "rejected")) <= MAX_TOKENS
    ]
    dropped = len(pairs) - len(kept)
    print(f"{len(kept)} pairs, dropped {dropped} over {MAX_TOKENS} tokens")

    model = PeftModel.from_pretrained(load_base(four_bit=True), args.adapter, is_trainable=True)
    initial = adapter_weights(model)
    # 1 x 16 gives the same gradient as 2 x 8. TRL holds policy and reference logits together, about
    # 20 bytes per token per vocabulary entry, so two 1,400-token pairs would not fit on a T4.
    config = trainer_args(args.ckpt, args.lr, epochs=1, batch=1, accumulation=16)
    config["train_sampling_strategy"] = "sequential"
    # No checkpoints: resuming would load only the "ref" adapter and reset the policy to SFT.
    config["save_strategy"] = "no"
    if args.method == "dpo":
        rows = [
            {
                "prompt": messages(p["text"]),
                "chosen": answer(p["chosen"]),
                "rejected": answer(p["rejected"]),
            }
            for p in kept
        ]
        trainer = DPOTrainer(
            model=model,
            args=DPOConfig(**config, beta=0.1),
            train_dataset=Dataset.from_list(rows),
            processing_class=tok,
        )
        # TRL must score the reference with a frozen copy of the SFT adapter, not the bare base.
        params = dict(model.named_parameters())
        for name, value in initial.items():
            ref = params[name.replace(".default.", ".ref.")]
            if ref.requires_grad or not torch.equal(ref, value):
                raise RuntimeError(f"DPO reference differs from the SFT adapter at {name}")
    else:
        rows = [{"prompt": messages(p["text"]), "completion": answer(p["chosen"])} for p in kept]
        trainer = SFTTrainer(
            model=model,
            args=SFTConfig(**config),
            train_dataset=Dataset.from_list(rows),
            processing_class=tok,
        )
    info = {"method": args.method, "lr": args.lr, "examples": len(kept), "dropped": dropped}
    train_and_save(trainer, initial, args.out, info)


if __name__ == "__main__":
    main()
