"""Build a private Kaggle script kernel for a job. Add --push to upload and start it.

Run: python kaggle/push.py train --push
     python kaggle/push.py evaluate --splits dev,test --push

The Kaggle CLI uploads only the kernel's one code file, so the code and data travel inside it
as a base64 zip.
"""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCELERATOR = "NvidiaTeslaT4"
MAX_SOURCE_BYTES = 1_000_000
LLAMA_WHEELS = "https://abetlen.github.io/llama-cpp-python/whl"
LLAMA_COMMIT = "f05cf4676af46c2f017c0e6ba25b6e20204f700e"  # vendored in llama-cpp-python 0.3.29
FILES = {
    "train": ["train/*.py", "kaggle/run.py"]
    + [f"data/{n}.jsonl" for n in ("sft", "mine", "dev", "synth_sft", "synth_mine")],
    "evaluate": ["kaggle/evaluate.py", "scripts/predict.py"]
    + [f"data/{n}.jsonl" for n in ("sft", "dev", "test")],
}

# No GPU quota is spent on the wrong machine: the first step fails if this is not a T4.
CHECK_T4 = """
gpu = "none"
if shutil.which("nvidia-smi"):
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip() or "none"
if "T4" not in gpu:
    sys.exit(f"This kernel needs a Tesla T4 but got: {gpu}. Set the accelerator to GPU T4 x2.")
"""

KERNEL = """\
import base64, glob, io, os, shutil, subprocess, sys, zipfile
@CHECK@
def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

zipfile.ZipFile(io.BytesIO(base64.b64decode("@PAYLOAD@"))).extractall("/tmp/dpo-extract")
@SETUP@
subprocess.run([sys.executable, "/tmp/dpo-extract/kaggle/@ENTRY@.py"], check=True)
"""

SETUP_TRAIN = """
pip("trl==0.29.1", "peft==0.18.1", "bitsandbytes==0.49.2", "transformers==5.8.0",
    "accelerate==1.13.0", "datasets==4.7.0")
"""

SETUP_EVALUATE = """
pip("--only-binary", "llama-cpp-python", "llama-cpp-python==0.3.29",
    "--extra-index-url", "@WHEELS@/@BUILD@")
os.environ |= {"SPLITS": "@SPLITS@", "RUNS": "@RUNS@"}
if "@BUILD@" != "cpu":
    pip("peft==0.18.1", "transformers==5.8.0", "sentencepiece")
    libs = glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/*/lib")
    libs += ["/usr/local/cuda/lib64", os.environ.get("LD_LIBRARY_PATH", "")]
    os.environ["LD_LIBRARY_PATH"] = ":".join(libs)
    check = "import llama_cpp; assert llama_cpp.llama_supports_gpu_offload(), 'no GPU build'"
    subprocess.run([sys.executable, "-c", check], check=True)
    for cmd in (["init", "-q", "/tmp/llama.cpp"],
                ["-C", "/tmp/llama.cpp", "fetch", "-q", "--depth", "1",
                 "https://github.com/ggml-org/llama.cpp", "@COMMIT@"],
                ["-C", "/tmp/llama.cpp", "checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", *cmd], check=True)
"""


def payload(job: str) -> str:
    files = [f for g in ["dpo_extract/*.py", *FILES[job]] for f in sorted(ROOT.glob(g))]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_LZMA) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", choices=FILES)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="evaluate only: baselines without a GPU")
    ap.add_argument("--splits", default="dev", help="evaluate only: dev, test or dev,test")
    ap.add_argument("--runs", default="", help="evaluate only: comma-separated systems")
    ap.add_argument("--suffix", default="", help="added to the kernel name")
    a = ap.parse_args()
    if a.cpu and a.job == "train":
        ap.error("training needs a GPU")

    source = KERNEL
    for key, value in {
        "CHECK": "" if a.cpu else CHECK_T4,
        "SETUP": SETUP_TRAIN if a.job == "train" else SETUP_EVALUATE,
        "ENTRY": "run" if a.job == "train" else "evaluate",
        "WHEELS": LLAMA_WHEELS,
        "BUILD": "cpu" if a.cpu else "cu125",
        "SPLITS": a.splits,
        "RUNS": a.runs,
        "COMMIT": LLAMA_COMMIT,
        "PAYLOAD": payload(a.job),
    }.items():
        source = source.replace(f"@{key}@", value)
    if len(source) > MAX_SOURCE_BYTES:
        raise SystemExit(f"kernel source is {len(source)} bytes, over {MAX_SOURCE_BYTES}")

    from kaggle import api  # reads the local Kaggle credentials on import

    username = api.get_config_value("username")
    if not username:
        raise SystemExit("no Kaggle username found: set up kaggle.json first")
    title = f"dpo-extract-{a.job}{a.suffix}"
    build = ROOT / "kaggle" / "build" / title
    build.mkdir(parents=True, exist_ok=True)
    (build / "main.py").write_text(source, encoding="utf-8")
    metadata = {
        "id": f"{username}/{title}",
        "title": title,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not a.cpu,
        "enable_internet": True,
    }
    if not a.cpu:
        metadata["machine_shape"] = ACCELERATOR
        if a.job == "evaluate":
            metadata["kernel_sources"] = [f"{username}/dpo-extract-train"]
    (build / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"built {build} ({len(source) / 1024:.0f} KiB)")
    if a.push:
        result = api.kernels_push(str(build), acc=None if a.cpu else ACCELERATOR)
        if result.error:
            raise SystemExit(f"push failed: {result.error}")
        print(f"pushed version {result.version_number}")


if __name__ == "__main__":
    main()
