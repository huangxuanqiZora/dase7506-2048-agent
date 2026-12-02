"""Small RL hyper-parameter sweep for the 2048 LLM (run on a Kaggle GPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

BASE = "results/models/llm_dagger_5k"
CONFIGS = [
    {"name": "lr5e-6", "lr": 5e-6, "w": 0.01, "steps": 600, "ng": 4, "temp": 1.0},
    {"name": "lr1e-5", "lr": 1e-5, "w": 0.01, "steps": 600, "ng": 4, "temp": 1.0},
    {"name": "lr2e-5", "lr": 2e-5, "w": 0.01, "steps": 600, "ng": 4, "temp": 1.0},
    {"name": "lr3e-5", "lr": 3e-5, "w": 0.01, "steps": 600, "ng": 4, "temp": 1.0},
    {"name": "pot0", "lr": 1e-5, "w": 0.0, "steps": 600, "ng": 4, "temp": 1.0},
    {"name": "pot05", "lr": 1e-5, "w": 0.05, "steps": 600, "ng": 4, "temp": 1.0},
    {"name": "steps400", "lr": 1e-5, "w": 0.01, "steps": 400, "ng": 4, "temp": 1.0},
    {"name": "temp08", "lr": 1e-5, "w": 0.01, "steps": 600, "ng": 4, "temp": 0.8},
]


def run(cmd: list[str]) -> int:
    print(">>>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def main() -> None:
    results = []
    for c in CONFIGS:
        name = c["name"]
        out = f"results/models/llm_rl_tune_{name}"
        run([
            sys.executable, "-m", "src.llm_rl",
            "--adapter", BASE,
            "--samples", "4000",
            "--max-steps", str(c["steps"]),
            "--batch-size", "2",
            "--grad-accum", "4",
            "--num-generations", str(c["ng"]),
            "--lr", str(c["lr"]),
            "--w-potential", str(c["w"]),
            "--temperature", str(c["temp"]),
            "--out", out,
            "--fp16",
        ])
        run([
            sys.executable, "-m", "src.evaluate_llm",
            "--adapter", out,
            "--seeds", "10",
            "--max-steps", "600",
            "--max-new-tokens", "3",
            "--device", "cuda",
            "--tag", f"tune_{name}",
        ])
        path = Path(f"results/eval_llm_tune_{name}.json")
        if path.exists():
            s = json.loads(path.read_text(encoding="utf-8"))["summary"]
            results.append({
                "config": c,
                "mean": s["mean_score"],
                "median": s["median_score"],
                "tile": s["best_max_tile"],
                "reach_2048": s["reach_2048_rate"],
            })
            print(
                f"[{name}] mean={s['mean_score']:.1f} median={s['median_score']:.1f} "
                f"tile={s['best_max_tile']} 2048={s['reach_2048_rate']:.2f}",
                flush=True,
            )

    out = Path("results/tune_summary.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    print(f"{'config':12s} {'mean':>8s} {'median':>8s} {'tile':>5s} {'2048':>5s}")
    for r in results:
        print(
            f"{r['config']['name']:12s} {r['mean']:8.1f} {r['median']:8.1f} "
            f"{r['tile']:5d} {r['reach_2048']:5.2f}"
        )


if __name__ == "__main__":
    main()
