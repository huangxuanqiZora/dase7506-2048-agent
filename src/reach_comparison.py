"""Compare the 2048 success rates of two frozen policies on identical seeds."""

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np

from src.training_io import file_sha256


def wilson(hits, n):
    z = 1.95996398454
    p = hits / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * sqrt((p*(1-p) + z*z/(4*n))/n) / denominator
    return [max(0., center - half), min(1., center + half)]


def read_games(path, seeds, cap):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(data["episodes"], key=lambda e: e["seed"])
    if data["max_steps"] != cap or [e["seed"] for e in rows] != seeds:
        raise ValueError(f"Episode seeds or step cap differ from the protocol in {path}")
    for e in rows:
        if (e["reached_2048"] != (e["max_tile"] >= 2048) or
                not 1 <= e["steps"] <= cap or not (e["terminated"] or e["truncated"]) or
                e.get("fallback_moves", 0) or e["no_op_count"]):
            raise ValueError(f"Invalid episode at {path}, seed {e['seed']}")
    hits = np.array([int(e["reached_2048"]) for e in rows])
    return hits, dict(path=path.as_posix(), sha256=file_sha256(path),
                      games=len(rows), reached=int(hits.sum()), rate=float(hits.mean()),
                      rate_wilson_ci95=wilson(int(hits.sum()), len(rows)),
                      mean_score=float(np.mean([e["score"] for e in rows])),
                      mean_steps=float(np.mean([e["steps"] for e in rows])),
                      truncated=sum(bool(e["truncated"]) for e in rows))


def compare(protocol, before, after):
    start, end = protocol["episode_splits_inclusive"]["test"]
    seeds = list(range(start, end + 1))
    old, old_report = read_games(before, seeds, protocol["max_steps"])
    new, new_report = read_games(after, seeds, protocol["max_steps"])
    diff = new - old
    means = np.random.default_rng(0).choice(diff, (10000, len(seeds))).mean(axis=1)
    return dict(before=old_report, after=new_report,
                target=protocol["target"], achieved=new_report["rate"] >= protocol["target"],
                improvement_percentage_points=100 * float(diff.mean()),
                paired_bootstrap_ci95_percentage_points=(100 * np.quantile(means, [.025, .975])).tolist(),
                both_success=int((old * new).sum()), gained=int((diff == 1).sum()),
                lost=int((diff == -1).sum()), neither=int(((1-old)*(1-new)).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "before", "after", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    report = compare(json.loads(args.protocol.read_text(encoding="utf-8")), args.before, args.after)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
