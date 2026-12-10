"""Play before and after policies on identical seeds and save paired 2048 statistics."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / "results/models/distilled_2048/policy.pt")
    parser.add_argument("--after", type=Path, default=ROOT / "results/models/reach2048_single/policy.pt")
    parser.add_argument("--start-seed", type=int, default=95000)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.games < 1 or args.start_seed < 0:
        parser.error("Specify a nonnegative first seed and a positive game count")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"episode_splits_inclusive": {"test": [args.start_seed, args.start_seed + args.games - 1]},
                "max_steps": 2000, "target": 0.8}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    for name, model in (("before", args.before), ("after", args.after)):
        cmd = [sys.executable, "-m", "src.benchmark_policy", "deployed", "--checkpoint", str(model.resolve()),
               "--start-seed", str(args.start_seed), "--seeds", str(args.games), "--max-steps", "2000",
               "--batch-size", "24", "--device", args.device, "--out", str(out / (name + ".json"))]
        if name == "after":
            cmd.extend(["--compare", str(out / "before.json")])
        subprocess.run(cmd, cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "src.reach_comparison", out / "protocol.json",
                    out / "before.json", out / "after.json", out / "paired.json"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
