"""Validate the final ablation games and summarize prespecified, seed-paired contrasts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.reach_comparison import compare, read_games
from src.training_io import file_sha256


RUNS = {
    "released": "reference_runs/full_qwen.json",
    "no_tuples": "feature_runs/no_tuples.json",
    "no_row": "feature_runs/no_row.json",
    "no_gain": "feature_runs/no_gain.json",
    "no_goal": "feature_runs/no_goal.json",
    "feature_sum": "feature_runs/feature_sum.json",
    "trained_td": "reference_runs/trained_td_sum.json",
    "initial_td": "reference_runs/initial_td_sum.json",
    "refit_full": "refit_runs/full.json",
    "refit_no_tuples": "refit_runs/no_tuples.json",
    "previous": "reference_runs/previous_qwen.json",
}
CONTRASTS = [
    *(("released", arm) for arm in ("no_tuples", "no_row", "no_gain", "no_goal", "trained_td", "previous", "feature_sum")),
    ("trained_td", "initial_td"),
    ("refit_full", "refit_no_tuples"),
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, out):
    protocol = read_json(root / "protocol.json")
    first, last = protocol["episode_splits_inclusive"]["test"]
    seeds = list(range(first, last + 1))
    audit = read_json(Path("experiments/reach80/td_audit.json"))
    protected = {**protocol["frozen_sha256"], **audit["preservation_checks"]}
    for arm in ("before", "after"):
        historic = audit["primary"][arm]
        protected[historic["path"]] = historic["sha256"]
    for path, expected in protected.items():
        if file_sha256(path.replace("\\", "/")) != expected:
            raise ValueError(f"Protected file changed: {path}")

    metrics, games, table, all_rows = {}, {}, [], []
    for name, filename in RUNS.items():
        path = root / filename
        doc = read_json(path)
        _, stats = read_games(path, seeds, protocol["max_steps"])
        episodes = sorted(doc["episodes"], key=lambda e: e["seed"])
        if any((e["terminated"] == e["truncated"]) or (e["truncated"] and e["steps"] != protocol["max_steps"])
               or e["fallback_moves"] != 0 for e in episodes):
            raise ValueError(f"Invalid termination or fallback in {filename}")
        if stats["rate"] != doc["summary"]["reach_2048_rate"] or stats["mean_score"] != doc["summary"]["mean_score"]:
            raise ValueError(f"Reported and recomputed outcomes differ in {filename}")
        stats["path"] = filename
        stats["max_tile_counts"] = dict(sorted(Counter(e["max_tile"] for e in episodes).items()))
        metrics[name], games[name] = stats, episodes
        low, high = stats["rate_wilson_ci95"]
        table.append(dict(arm=name, games=len(episodes), reached_2048=stats["reached"], rate_pct=100*stats["rate"],
                          ci95_low_pct=100*low, ci95_high_pct=100*high, mean_score=stats["mean_score"],
                          mean_steps=stats["mean_steps"], truncated=stats["truncated"], raw_file=filename))
        all_rows.extend(dict(arm=name, **e) for e in episodes)

    contrasts = []
    for a, b in CONTRASTS:
        stats = compare(protocol, root / RUNS[b], root / RUNS[a])
        low, high = stats["paired_bootstrap_ci95_percentage_points"]
        contrasts.append(dict(arm=a, comparison_arm=b, diff_pp=stats["improvement_percentage_points"],
                              ci95_low_pp=low, ci95_high_pp=high, only_arm_succeeded=stats["gained"],
                              only_comparison_succeeded=stats["lost"], both_succeeded=stats["both_success"],
                              neither_succeeded=stats["neither"]))
    pairing_checks = {}
    for a, b in (("released", "refit_full"), ("feature_sum", "trained_td")):
        pairing_checks[f"{a}_vs_{b}"] = sum(x != y for x, y in zip(games[a], games[b], strict=True))
    report = dict(protocol_sha256=file_sha256(root/"protocol.json"), scorer_control_sha256=file_sha256(root/"scorer_control.json"),
                  metrics=metrics, contrasts=contrasts, differing_episode_records=pairing_checks,
                  protected_files_sha256=protected)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("metrics", table), ("contrasts", contrasts), ("episodes", all_rows)):
        write_csv(out / (name + ".csv"), rows)
    with (out / "summary.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Verified {len(RUNS)} x {len(seeds)} episodes, {len(contrasts)} paired comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.run, args.out)
