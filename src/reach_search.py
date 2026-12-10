"""Expectimax inference with a trained 65,536-entry row-value network export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np


def search_binary():
    source = Path(__file__).with_suffix(".cs")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    build_dir = source.parents[1] / ".runtime" / "reach_search"
    build_dir.mkdir(parents=True, exist_ok=True)
    target = build_dir / f"search-{digest}.exe"
    if not target.exists():
        compiler = shutil.which("csc") or shutil.which("mcs")
        if os.name == "nt" and not compiler:
            compiler = str(Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe")
        if not compiler:
            raise RuntimeError("Install a C# compiler (csc or mcs) and Mono on Linux.")
        with tempfile.TemporaryDirectory(dir=build_dir) as tmp:
            exe = Path(tmp) / target.name
            subprocess.run([compiler, "-nologo", "-optimize+", "-platform:x64", f"-out:{exe}", str(source)], check=True)
            if not target.exists():
                try:
                    os.rename(exe, target)
                except FileExistsError:
                    pass
    return [str(target)] if os.name == "nt" else ["mono", str(target)]


class ReachSearch:
    def __init__(self, rows_path, depth=3, cutoff=0.003, threads=6):
        rows = np.load(rows_path, allow_pickle=False)
        if rows.shape != (65536,) or not np.isfinite(rows).all():
            raise ValueError("Expected a finite row-value table with 65,536 entries")
        if not (1 <= depth <= 8 and 0 <= cutoff <= 1 and threads >= 1):
            raise ValueError("Invalid search depth, cutoff or thread count")
        self.shifts = np.arange(0, 64, 4, dtype=np.uint64)
        self.engine = subprocess.Popen(search_binary() + [str(depth), str(cutoff), str(threads)],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.engine.stdin.write(rows.astype("<f4").tobytes())
        self.engine.stdin.flush()

    def close(self):
        if self.engine.stdin and not self.engine.stdin.closed:
            self.engine.stdin.close()
        self.engine.wait()
        self.engine.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def score_levels(self, levels):
        levels = np.asarray(levels)
        if levels.ndim != 3 or levels.shape[1:] != (4, 4) or np.any((levels < 0) | (levels > 14)):
            raise ValueError("Expected batched 4x4 rank boards in the supported range")
        boards = np.bitwise_or.reduce(levels.reshape(-1, 16).astype(np.uint64) << self.shifts, axis=1)
        self.engine.stdin.write(struct.pack("<i", len(boards)) + boards.astype("<u8").tobytes())
        self.engine.stdin.flush()
        data = self.engine.stdout.read(len(boards) * 32)
        if len(data) != len(boards) * 32:
            raise RuntimeError("Incomplete response from search engine")
        return np.frombuffer(data, dtype="<f8").reshape(-1, 4)

    def __call__(self, boards, masks):
        from src.game import values_to_levels
        scores = self.score_levels(values_to_levels(boards))
        if not np.array_equal(np.isfinite(scores), masks):
            raise ValueError("Search and environment legal moves differ")
        return scores.argmax(1)


def main():
    from src.benchmark_policy import evaluate
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rows", type=Path, help="Row values for research comparisons")
    source.add_argument("--model-dir", type=Path, help="Frozen model with policy.json and learned row values")
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--cutoff", type=float)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model_dir:
        if args.depth is not None or args.cutoff is not None:
            parser.error("The packaged model specifies depth and cutoff in policy.json")
        spec = json.loads((args.model_dir / "policy.json").read_text(encoding="utf-8"))
        args.rows = (args.model_dir / spec["rows_file"]).resolve()
        if not args.rows.is_relative_to(args.model_dir.resolve()):
            parser.error("Expected the row table inside the model directory")
        if hashlib.sha256(args.rows.read_bytes()).hexdigest() != spec["rows_sha256"]:
            parser.error("Row table SHA-256 differs from the frozen manifest")
        args.depth, args.cutoff = spec["depth"], spec["cutoff"]
    elif args.depth is None:
        parser.error("Specify --depth for research evaluation with --rows")
    elif args.cutoff is None:
        args.cutoff = 0.003
    if args.out.exists():
        parser.error("Choose a fresh output file")
    started = time.perf_counter()
    with ReachSearch(args.rows, args.depth, args.cutoff, args.threads) as policy:
        result = evaluate(policy, range(args.start_seed, args.start_seed + args.games), args.max_steps, args.batch)
    result.update(args=vars(args), rows_sha256=hashlib.sha256(args.rows.read_bytes()).hexdigest(),
                  backend_sha256=hashlib.sha256(Path(__file__).with_suffix(".cs").read_bytes()).hexdigest(),
                  wall_seconds=time.perf_counter()-started, engine="real TileEnv, UP RIGHT DOWN LEFT")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, default=str)
    print(json.dumps(result["summary"]), result["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
