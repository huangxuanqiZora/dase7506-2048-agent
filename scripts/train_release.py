"""Train the released single-move 2048 policy on one CUDA GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
PAIRED = EXP / "paired_20261210"
REACH = EXP / "reach80"
STAGES = ("sft", "dagger", "grpo", "distill", "rows", "td1", "td2", "qwen")
# The third column is used only for stages explicitly skipped with --start.
ARTIFACTS = {
    "sft_data": ("sft", "sft.jsonl", PAIRED / "sft.jsonl"),
    "sft": ("sft", "sft/adapter_model.safetensors", PAIRED / "sft/adapter_model.safetensors"),
    "dagger": ("dagger", "dagger/adapter_model.safetensors", PAIRED / "dagger/adapter_model.safetensors"),
    "states": ("dagger", "student.npz", PAIRED / "student.npz"),
    "rl": ("grpo", "rl/adapter_model.safetensors", PAIRED / "rl/adapter_model.safetensors"),
    "parent": ("distill", "distill/best.pt", EXP / "distill_afterstate/best.pt"),
    "rows": ("rows", "rows/rows.npy", REACH / "value/rows.npy"),
    "td1": ("td1", "td1/best.pt", REACH / "td_tc_stable/best.pt"),
    "td2": ("td2", "td2/best.pt", REACH / "td_long/best.pt"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--base", type=Path, default=ROOT / ".runtime/qwen_base", help="Local Qwen base directory")
    parser.add_argument("--start", choices=STAGES, default="sft")
    parser.add_argument("--stop", choices=STAGES, default="qwen")
    parser.add_argument("--source-run", type=Path, help="Take skipped stages from a previous run's protocol.json")
    parser.add_argument("--smoke", action="store_true", help="Use small real training and validation budgets")
    args = parser.parse_args()
    start, stop = STAGES.index(args.start), STAGES.index(args.stop)
    if start > stop or (start == 0 and args.source_run):
        parser.error("Choose an ordered stage interval. --source-run requires skipping at least one stage.")
    stages = STAGES[start:stop + 1]
    out, base = args.out.resolve(), args.base.resolve()
    if out.exists():
        parser.error(f"Choose a new --out directory: {out}")
    previous = {}
    if args.source_run:
        with (args.source_run / "protocol.json").open(encoding="utf-8") as stream:
            previous = json.load(stream)["artifacts"]
    files = {}
    for key, (stage, relative, archive) in ARTIFACTS.items():
        if STAGES.index(stage) < start:
            files[key] = (args.source_run.resolve() / previous[key]) if args.source_run else archive
        else:
            files[key] = out / relative

    simple = EXP / "distill_inputs/simple"
    boards = [REACH / "td_demo/train.npz", REACH / "direct_dagger_labels/train.npz"]
    external = {
        "sft": [ROOT / "data/teacher_d1aug_r0.npz"],
        "dagger": [files["sft"], files["sft_data"]],
        "grpo": [files["dagger"], files["states"]],
        "distill": [files["rl"], simple / "train.npz", simple / "dev.npz"],
        "rows": [files["parent"]],
        "td1": [files["rows"]],
        "td2": [files["rows"], files["td1"]],
        "qwen": [files["parent"], files["td2"], *boards],
    }
    required = {p for stage in stages for p in external[stage] if not p.is_relative_to(out)}
    if start <= STAGES.index("distill"):
        required.update(base / name for name in ("config.json", "model.safetensors"))
        if start < STAGES.index("distill"):
            required.update(base / name for name in ("tokenizer.json", "tokenizer_config.json"))
    required.update(p.parent / "adapter_config.json" for p in list(required) if p.name == "adapter_model.safetensors")
    missing = sorted(str(p) for p in required if not p.is_file())
    if missing:
        parser.error("Extract the required Release files before training:\n" + "\n".join(missing))

    import torch
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA-enabled PyTorch installation and a visible NVIDIA GPU.")
    if not torch.cuda.is_bf16_supported() and any(s not in ("td1", "td2") for s in stages):
        parser.error("The neural training recipe requires CUDA bfloat16 support.")
    out.mkdir(parents=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTHONIOENCODING="utf-8")
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    protocol = dict(stages=list(stages), smoke=args.smoke, base=str(base), source_run=str(args.source_run or ""),
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                    artifacts={k: str(p.relative_to(out) if p.is_relative_to(out) else p) for k, p in files.items()},
                    completed=[])
    def save_protocol():
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    save_protocol()

    def run(label, module, *options):
        command = [sys.executable, "-u", "-m", f"src.{module}", *map(str, options)]
        log_path = out / f"{label}.log"
        print(f"{label} -> {log_path}", flush=True)
        with log_path.open("x", encoding="utf-8") as log:
            log.write(json.dumps(command) + "\n")
            log.flush()
            status = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if status.returncode:
            print(log_path.read_text(encoding="utf-8", errors="replace")[-3500:], file=sys.stderr)
            raise SystemExit(f"{label} failed with exit code {status.returncode}. See {log_path}")
        protocol["completed"].append(label)
        save_protocol()

    smoke = args.smoke
    sft_options = ["--model-id", base, "--bf16", "--batch-size", 2 if smoke else 8, "--grad-accum", 1, "--seed", 0]
    if smoke:
        sft_options += ["--warmup-steps", 0]
    if "sft" in stages:
        run("01_data", "llm_data", "--teacher-only", "--max-samples", 8 if smoke else 5000, "--out", files["sft_data"])
        run("02_sft", "train_llm_sft", *sft_options, "--data", files["sft_data"], "--epochs", 1 if smoke else 2,
            "--out", files["sft"].parent)
    if "dagger" in stages:
        run("03_collect", "llm_dagger", "--model-id", base, "--device", "cuda", "--dtype", "bfloat16",
            "--episode-batch-size", 24, "--seed-start", 30000, "--games", 2 if smoke else 10,
            "--max-steps", 8 if smoke else 1000, "--adapter", files["sft"].parent, "--base-data", files["sft_data"],
            "--out-data", out / "dagger.jsonl", "--combined-data", out / "combined.jsonl", "--out-states", files["states"])
        run("04_dagger", "train_llm_sft", *sft_options, "--epochs", 1, "--resume-adapter", files["sft"].parent,
            "--data", out / "combined.jsonl", "--out", files["dagger"].parent)
    if "grpo" in stages:
        steps = 2 if smoke else 200
        run("05_grpo", "llm_rl", "--model-id", base, "--bf16", "--adapter", files["dagger"].parent,
            "--data", files["states"], "--samples", 2 * steps, "--max-steps", steps, "--batch-size", 2,
            "--grad-accum", 4, "--num-generations", 4, "--seed", 0, "--out", files["rl"].parent)
    if "distill" in stages:
        run("06_transitions", "row_features", out / "row_coefficients.pt")
        run("07_distill", "distill_policy", "--base", base, "--adapter", files["rl"].parent,
            "--row-coefficients", out / "row_coefficients.pt", "--train", simple / "train.npz", "--dev", simple / "dev.npz",
            "--epochs", 1 if smoke else 12, "--examples-per-epoch", 96 if smoke else 65536, "--batch", 256,
            "--lr", 0.0002, "--seed", 7, "--play-every", 0 if smoke else 2, "--out", files["parent"].parent)
        run("08_export_parent", "export_policy", files["parent"], out / "distill/policy.pt")
    if "rows" in stages:
        run("09_rows", "train_reach_value", "--parent", files["parent"], "--steps", 2 if smoke else 384,
            "--seed", 701, "--out", files["rows"].parent)
    short_dev = ["--dev-games", 2, "--dev-max-steps", 32] if smoke else []
    if "td1" in stages:
        run("10_td1", "reach_td", "--base", files["rows"], "--start-seed", 262000, "--games", 8 if smoke else 65536,
            "--chunk", 8 if smoke else 64, "--check-every", 8192, "--optimistic", 3000, "--goal-bonus", 4000,
            "--tc", "--alpha", 0.012, "--epsilon", 0.001, *short_dev, "--out", files["td1"].parent)
    if "td2" in stages:
        run("11_td2", "reach_td", "--base", files["rows"], "--resume", files["td1"],
            "--start-seed", 330000, "--games", 8 if smoke else 262144, "--chunk", 8 if smoke else 256,
            "--check-every", 32768, "--alpha", 0.12, "--epsilon", 0, *short_dev, "--out", files["td2"].parent)
    if "qwen" in stages:
        run("12_qwen", "reach_td_qwen", "--parent", files["parent"], "--td", files["td2"], "--data", *boards,
            "--boards-per-file", 256 if smoke else 48000, "--updates", 2 if smoke else 192, *short_dev,
            "--out", out / "qwen")
        print(f"Final policy: {out / 'qwen/policy.pt'}")


if __name__ == "__main__":
    main()
