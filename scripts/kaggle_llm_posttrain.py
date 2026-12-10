"""Run an isolated SFT -> DAgger -> GRPO experiment with paired held-out games."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protected_hashes():
    files = [*ROOT.glob("data/*.npz"), *ROOT.glob("results/eval_*.json"),
             *ROOT.glob("results/models/llm_rl_qwen05b/*")]
    return {str(p.relative_to(ROOT)): digest(p) for p in files if p.is_file()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--start-seed", type=int, default=41000)
    ap.add_argument("--dagger-seed", type=int, default=30000)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=2000, help="Game evaluation horizon")
    ap.add_argument("--episode-batch-size", type=int, default=16)
    ap.add_argument("--sft-samples", type=int, default=5000)
    ap.add_argument("--rl-steps", type=int, default=200)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--parent-adapter", type=Path, help="Reuse an existing DAgger parent with --student-states")
    ap.add_argument("--student-states", type=Path, help="DAgger NPZ with episode_seeds and visited boards")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda requires a CUDA-enabled PyTorch installation and a visible GPU")
    if bool(args.parent_adapter) != bool(args.student_states):
        ap.error("--parent-adapter and --student-states must be supplied together")
    if min(args.seeds, args.games, args.max_steps, args.episode_batch_size, args.sft_samples, args.rl_steps) < 1:
        ap.error("sample counts and step limits must be positive")
    held_out = set(range(args.start_seed, args.start_seed + args.seeds))
    training_seeds = set(range(args.dagger_seed, args.dagger_seed + args.games))
    if args.student_states:
        with np.load(args.student_states, allow_pickle=False) as cache:
            training_seeds = set(map(int, cache["episode_seeds"]))
    for path in (ROOT / "data").glob("*.npz"):
        with np.load(path, allow_pickle=False) as cache:
            if "meta" in cache:
                training_seeds.update(x["seed"] for x in json.loads(cache["meta"].item()))
    if held_out.intersection(training_seeds | set(range(2026, 2126))):
        ap.error("evaluation seeds overlap the training trajectories or historical evaluation")

    name = datetime.now(timezone.utc).strftime("paired_%Y%m%dT%H%M%S%fZ")
    out = (args.run_dir or ROOT / "experiments" / name).resolve()
    archive = Path(str(out) + ".zip")
    if archive.exists():
        ap.error(f"archive already exists: {archive}")
    out.mkdir(parents=True, exist_ok=False)
    # Record protocol, dependencies and original artifacts before any model sees a test board.
    originals = protected_hashes()
    dtype = "float32" if args.device == "cpu" else ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
    precision = {"float32": "--use-cpu", "bfloat16": "--bf16", "float16": "--fp16"}[dtype]
    base = ["--model-id", args.model_id]
    protocol = dict(args=vars(args), dtype=dtype, held_out_seeds=sorted(held_out),
                    rl_seed=0, sft_seed=0, precision=precision, original_sha256=originals,
                    versions={p: importlib.metadata.version(p) for p in
                              ["torch", "numpy", "gymnasium-2048", "transformers", "trl", "peft", "accelerate", "datasets"]})
    revision = Path(args.model_id) / "revision.txt"
    if revision.is_file():
        protocol["base_revision"] = revision.read_text().strip()
    if args.device == "cuda":
        protocol["gpu"] = torch.cuda.get_device_name(0)
        protocol["cuda_version"] = torch.version.cuda
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, default=str), encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
    if args.device == "cuda" and torch.cuda.device_count() > 1:
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]

    def run(stage, module, *options):
        cmd = [sys.executable, "-u", "-m", module, *map(str, options)]
        print(f"{stage} -> {out / (stage + '.log')}", flush=True)
        with (out / (stage + ".log")).open("x", encoding="utf-8") as log:
            log.write(json.dumps(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    sft_data = out / "sft.jsonl"
    sft, parent, child = out / "sft", out / "dagger", out / "rl"
    states, combined = out / "student.npz", out / "combined.jsonl"
    inference = ["--device", args.device, "--dtype", dtype, "--episode-batch-size", args.episode_batch_size]
    sft_options = [*base, "--batch-size", 8, "--grad-accum", 1, "--seed", 0, precision]
    if args.parent_adapter:
        parent, states = args.parent_adapter.resolve(), args.student_states.resolve()
    else:
        run("01_data", "src.llm_data", "--teacher-only", "--max-samples", args.sft_samples, "--out", sft_data)
        run("02_sft", "src.train_llm_sft", *sft_options, "--data", sft_data, "--epochs", 2, "--out", sft)
        run("03_collect", "src.llm_dagger", *base, *inference, "--seed-start", args.dagger_seed,
            "--adapter", sft, "--games", args.games, "--base-data", sft_data, "--out-data", out / "dagger.jsonl",
            "--combined-data", combined, "--out-states", states)
        run("04_dagger", "src.train_llm_sft", *sft_options, "--resume-adapter", sft,
            "--data", combined, "--epochs", 1, "--out", parent)

    # With four completions per board, one device processes two board groups per update.
    run("05_rl", "src.llm_rl", *base, "--adapter", parent, "--data", states, "--out", child,
        "--samples", 2 * args.rl_steps, "--max-steps", args.rl_steps,
        "--batch-size", 2, "--grad-accum", 4, "--num-generations", 4, "--seed", 0, precision)
    eval_options = [*base, *inference, "--start-seed", args.start_seed, "--seeds", args.seeds,
                    "--max-steps", args.max_steps, "--max-new-tokens", 3]
    run("06_before", "src.evaluate_llm", *eval_options, "--adapter", parent, "--tag", "dagger",
        "--out", out / "before.json", "--probe-out", out / "before_boards.npz")
    run("07_after", "src.evaluate_llm", *eval_options, "--adapter", child, "--tag", "rl", "--out", out / "after.json")
    run("08_compare", "src.paired_analysis", "--run-dir", out)
    if protected_hashes() != originals:
        raise RuntimeError("Original artifact digests changed during the experiment")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for path in out.rglob("*"):
            if path.is_file():
                bundle.write(path, path.relative_to(out))
    print(f"Paired results: {out / 'paired.json'}\nArchive: {archive}", flush=True)


if __name__ == "__main__":
    main()
