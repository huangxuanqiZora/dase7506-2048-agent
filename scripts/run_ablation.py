"""Run the 11-arm final ablation on its published, paired 200-game seed block."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/final_ablation_20261210"


def run(module, *args):
    subprocess.run([sys.executable, "-m", "src." + module, *map(str, args)], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for all per-game and summary outputs")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for filename in ("protocol.json", "scorer_control.json"):
        shutil.copyfile(ARCHIVE / filename, out / filename)
    with (out / "protocol.json").open(encoding="utf-8") as stream:
        protocol = json.load(stream)
    first, last = protocol["episode_splits_inclusive"]["test"]
    run("ablate_reach_references", "--out", out / "reference_runs")
    run("ablate_reach_features", "--start-seed", first, "--games", last - first + 1,
        "--max-steps", protocol["max_steps"], "--batch-size", 24, "--out", out / "feature_runs")
    run("ablate_reach_refit", "--protocol", out / "protocol.json", "--out", out / "refit_runs")
    run("summarize_reach_ablation", "--run", out, "--out", out)


if __name__ == "__main__":
    main()
