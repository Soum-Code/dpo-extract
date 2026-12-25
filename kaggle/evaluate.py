"""Export adapters to Q4_K_M and F16 GGUF, then run every system with llama.cpp.

Uses both T4s when there are GPUs, otherwise the CPU. RUNS limits which systems run.

Adapters come from the training kernel's output. Without them only the baselines run.
"""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/kaggle/working")
MODELS = Path("/tmp/models")
LLAMA = Path("/tmp/llama.cpp")
BASE = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
QWEN = ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9")
NUEXTRACT = ("numind/NuExtract-2.0-2B-GGUF", "d038fea37fabeac3b790964dd3d2a5061dcbb110")


def export(name: str, adapter: Path) -> None:
    """Merge in full precision, convert to F16 and quantise. Runs in a child process."""
    import torch
    from llama_cpp import llama_model_quantize, llama_model_quantize_default_params
    from llama_cpp.llama_cpp import LLAMA_FTYPE_MOSTLY_Q4_K_M
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, revision = BASE
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged = MODELS / name
    model.save_pretrained(merged)
    AutoTokenizer.from_pretrained(repo, revision=revision).save_pretrained(merged)
    f16, q4 = MODELS / f"{name}-f16.gguf", OUT / f"{name}-q4_k_m.gguf"
    convert = [sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(merged)]
    subprocess.run([*convert, "--outtype", "f16", "--outfile", str(f16)], check=True)
    params = llama_model_quantize_default_params()
    params.ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M
    if llama_model_quantize(str(f16).encode(), str(q4).encode(), params) != 0:
        raise RuntimeError(f"quantising {name} failed")


def jobs(split: str, exported: list[str]) -> list[list[str]]:
    q4 = {n: OUT / f"{n}-q4_k_m.gguf" for n in exported}
    base, nu = MODELS / "qwen2.5-1.5b-instruct-q4_k_m.gguf", MODELS / "NuExtract-2.0-2B-Q4_K_M.gguf"
    runs = [(base, "base-3shot", ["--shots", "3"]), (base, "base-0shot", [])]
    runs += [(nu, "nuextract", ["--nuextract", "number"])] + [(p, n, []) for n, p in q4.items()]
    out = []
    for path, name, extra in runs:
        cmd = ["--model", str(path), "--name", name, "--split", split, *extra]
        out += [cmd, [*cmd, "--no-grammar"]]
    # Amounts are text here, so our grammar does not apply.
    text = ["--model", str(nu), "--name", "nuextract-text", "--split", split]
    out.append([*text, "--nuextract", "verbatim-string", "--no-grammar"])
    for n in exported:
        f16 = str(MODELS / f"{n}-f16.gguf")
        out.append(["--model", f16, "--name", f"{n}-f16", "--split", split])
    return out


def main() -> None:
    from huggingface_hub import hf_hub_download

    MODELS.mkdir(exist_ok=True)
    hf_hub_download(
        QWEN[0], "qwen2.5-1.5b-instruct-q4_k_m.gguf", revision=QWEN[1], local_dir=MODELS
    )
    hf_hub_download(
        NUEXTRACT[0], "NuExtract-2.0-2B-Q4_K_M.gguf", revision=NUEXTRACT[1], local_dir=MODELS
    )
    exported = []
    gpu = shutil.which("nvidia-smi") is not None
    selections = list(Path("/kaggle/input").rglob("selection.json"))
    if gpu and not selections:
        sys.exit("no training output is attached, so there is nothing to spend GPU time on")
    if selections:
        trained = selections[0].parent
        best = json.loads(selections[0].read_text(encoding="utf-8"))["best"]
        adapters = {"sft": "sft", "dpo": best["dpo"]["adapter"]}
        adapters["sft-continued"] = best["sft"]["adapter"]
        for name, folder in adapters.items():
            cmd = [sys.executable, __file__, "--export", name, str(trained / folder)]
            subprocess.run(cmd, check=True, cwd=ROOT)
            exported.append(name)

    flags = ["--gpu", "--threads", "2"] if gpu else ["--threads", str(os.cpu_count())]
    devices = ("0", "1") if gpu else ("",)
    free: Queue[str] = Queue()
    for d in devices:
        free.put(d)

    def run(cmd: list[str]) -> None:
        device = free.get()
        try:
            env = os.environ | {"CUDA_VISIBLE_DEVICES": device, "PYTHONPATH": str(ROOT)}
            script = [sys.executable, "scripts/predict.py", *flags, *cmd]
            subprocess.run(script, check=True, cwd=ROOT, env=env)
        finally:
            free.put(device)

    splits = os.environ.get("SPLITS", "dev").split(",")
    (OUT / "results").mkdir(exist_ok=True)
    (ROOT / "results").symlink_to(OUT / "results")
    wanted = os.environ.get("RUNS")
    todo = [j for s in splits for j in jobs(s, exported)]
    todo = [j for j in todo if not wanted or j[j.index("--name") + 1] in wanted.split(",")]
    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(run, todo))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--export":
        sys.path.insert(0, str(ROOT))
        export(sys.argv[2], Path(sys.argv[3]))
    else:
        main()
