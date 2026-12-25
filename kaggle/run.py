"""Run every training stage in order on one GPU, skipping stages whose output exists."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.dev_eval import pick_best  # noqa: E402

LRS = ("1e-5", "5e-5")


def stage(done: Path, module: str, *args: str | Path) -> None:
    if done.exists():
        print(f"== skip {done.name}, already done", flush=True)
        return
    print(f"== {module} {' '.join(map(str, args))}", flush=True)
    start = time.time()
    env = {
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    } | os.environ
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, env=env, check=True)
    print(f"== {module} took {(time.time() - start) / 60:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/out"))
    ap.add_argument("--ckpt", type=Path, default=Path("/tmp/ckpt"))
    args = ap.parse_args()
    out, ckpt = args.out.resolve(), args.ckpt.resolve()

    def evaluate(name: str) -> dict:
        path = out / "dev" / f"{name}.json"
        stage(path, "train.dev_eval", "--runs", f"{name}={out / name}", "--out", out / "dev")
        return json.loads(path.read_text(encoding="utf-8"))

    sft = out / "sft"
    stage(sft / "train.json", "train.sft", "--out", sft, "--ckpt", ckpt / "sft")
    sft_f1 = evaluate("sft")["micro_f1"]
    stage(out / "pairs_stats.json", "train.mine", "--adapter", sft, "--out", out)
    stats = json.loads((out / "pairs_stats.json").read_text(encoding="utf-8"))
    if not stats["rule_pass"]:
        print("== pair rule FAILED: continuing, but the DPO result must be reported as such")

    runs, steps = [], set()
    for method in ("dpo", "sft"):
        for lr in LRS:
            name = f"{method}-cont-{lr}"
            stage(
                out / name / "train.json",
                "train.continue_train",
                *("--method", method, "--lr", lr, "--adapter", sft),
                *("--pairs", out / "pairs.jsonl", "--out", out / name, "--ckpt", ckpt / name),
            )
            steps.add(json.loads((out / name / "train.json").read_text(encoding="utf-8"))["steps"])
            f1 = evaluate(name)["micro_f1"]
            runs.append({"method": method, "lr": float(lr), "adapter": name, "micro_f1": f1})
    if len(steps) != 1:
        raise RuntimeError(f"optimiser steps differ between runs: {steps}")

    selection = {
        "pair_rule_pass": stats["rule_pass"],
        "steps": steps.pop(),
        "sft_dev_micro_f1": sft_f1,
        "best": pick_best(runs),
        "runs": runs,
    }
    (out / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
