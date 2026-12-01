"""One-shot Kaggle runner: SFT -> DAgger -> GRPO/RLVR -> evaluation -> zip."""

from __future__ import annotations

import glob
import subprocess
import sys
import zipfile
from pathlib import Path


def run(cmd, check=True):
    print(">>>", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    if check and rc != 0:
        raise SystemExit(f"command failed ({rc}): {cmd}")
    return rc


def main() -> None:
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    print("device:", device, flush=True)
    py = sys.executable

    run([py, "-m", "src.llm_data", "--max-samples", "5000", "--out", "data/llm_sft_5k.jsonl"])

    sft = [
        py, "-m", "src.train_llm_sft",
        "--data", "data/llm_sft_5k.jsonl",
        "--epochs", "2", "--batch-size", "4", "--grad-accum", "2",
        "--out", "results/models/llm_sft_5k",
    ]
    sft += ["--fp16"] if device == "cuda" else ["--use-cpu"]
    run(sft)

    run([
        py, "-m", "src.llm_dagger",
        "--adapter", "results/models/llm_sft_5k",
        "--games", "10", "--device", device,
        "--base-data", "data/llm_sft_5k.jsonl",
        "--out-data", "data/llm_dagger_r1.jsonl",
        "--combined-data", "data/llm_combined.jsonl",
    ])

    retrain = [
        py, "-m", "src.train_llm_sft",
        "--data", "data/llm_combined.jsonl",
        "--resume-adapter", "results/models/llm_sft_5k",
        "--epochs", "1", "--batch-size", "4", "--grad-accum", "2",
        "--out", "results/models/llm_dagger_5k",
    ]
    retrain += ["--fp16"] if device == "cuda" else ["--use-cpu"]
    run(retrain)

    rl = [
        py, "-m", "src.llm_rl",
        "--adapter", "results/models/llm_dagger_5k",
        "--samples", "2000", "--max-steps", "200",
        "--batch-size", "2", "--grad-accum", "4", "--num-generations", "4",
        "--out", "results/models/llm_rl_qwen05b",
    ]
    rl += ["--fp16"] if device == "cuda" else ["--use-cpu"]
    run(rl, check=False)

    for tag, adapter in [
        ("llm_zeroshot_kaggle", None),
        ("llm_sft_5k_kaggle", "results/models/llm_sft_5k"),
        ("llm_dagger_5k_kaggle", "results/models/llm_dagger_5k"),
        ("llm_rl_kaggle", "results/models/llm_rl_qwen05b"),
    ]:
        if adapter and not Path(adapter).exists():
            print("skip missing adapter:", adapter, flush=True)
            continue
        cmd = [
            py, "-m", "src.evaluate_llm",
            "--seeds", "10", "--max-steps", "600", "--max-new-tokens", "3",
            "--device", device, "--tag", tag,
        ]
        if adapter:
            cmd += ["--adapter", adapter]
        run(cmd, check=False)

    zip_path = Path("/kaggle/working/llm_posttrain.zip")
    if not Path("/kaggle/working").exists():
        zip_path = Path("results/llm_posttrain.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob("results/eval_llm_*.json") + glob.glob("data/llm_*.jsonl"):
            z.write(f)
        for d in Path("results/models").glob("llm_*"):
            if d.is_dir():
                for f in d.rglob("*"):
                    if f.is_file():
                        z.write(f)
    print("zip:", zip_path, flush=True)


if __name__ == "__main__":
    main()
