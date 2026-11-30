"""Generate report figures from evaluation JSONs and training curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.paths import FIGURES_DIR, RESULTS_DIR  # noqa: E402

LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "heuristic": "Heuristic (1-ply)",
    "expectimax_d1": "Expectimax d1",
    "expectimax_d2": "Expectimax d2",
    "ppo_score": "PPO (score)",
    "ppo_shaped": "PPO (shaped)",
    "ppo_score_5m": "PPO (score)",
    "ppo_shaped_10m": "PPO (shaped)",
    "ppo_potential": "PPO (potential)",
    "distill_d1": "Distilled CNN",
    "distill_final": "Distilled CNN",
    "distill_final_tta": "Distilled CNN + TTA",
}

# Only these tags appear in the main comparison figures.
MAIN_TAGS = [
    "random",
    "greedy",
    "heuristic",
    "expectimax_d1",
    "ppo_score",
    "ppo_shaped",
    "distill_final",
    "distill_final_tta",
]

COLORS = {
    "random": "#9e9e9e",
    "greedy": "#8d6e63",
    "heuristic": "#1565c0",
    "expectimax_d1": "#0d47a1",
    "ppo_score": "#ef6c00",
    "ppo_shaped": "#e65100",
    "ppo_score_5m": "#ef6c00",
    "ppo_shaped_10m": "#e65100",
    "ppo_potential": "#bf360c",
    "distill_d1": "#2e7d32",
    "distill_final": "#2e7d32",
    "distill_final_tta": "#1b5e20",
}


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def discover_evals(results_dir: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(results_dir.glob("eval_*.json")):
        tag = path.stem[len("eval_"):]
        data = _load_json(path)
        if data and "summary" in data:
            out[tag] = data
    return out


def main_evals(results_dir: Path) -> dict[str, dict]:
    evals = discover_evals(results_dir)
    return {t: evals[t] for t in MAIN_TAGS if t in evals}


def _ordered(tags):
    return [t for t in MAIN_TAGS if t in tags]


def fig_learning_curves(results_dir: Path, out_dir: Path) -> None:
    curve_tags = {"ppo_score_5m", "ppo_shaped_10m", "ppo_potential"}
    curves = {}
    for path in sorted(results_dir.glob("curve_*.csv")):
        tag = path.stem[len("curve_"):]
        if tag not in curve_tags:
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        if len(rows) >= 1:
            curves[tag] = rows
    if not curves:
        return
    evals = main_evals(results_dir)
    plt.figure(figsize=(7.2, 4.2))
    for tag, rows in curves.items():
        xs = [int(r["timesteps"]) / 1e6 for r in rows]
        ys = [float(r["mean_score"]) for r in rows]
        plt.plot(xs, ys, marker="o", ms=3, lw=1.8, label=LABELS.get(tag, tag), color=COLORS.get(tag))
    for tag, data in evals.items():
        if tag.startswith("ppo") or tag.startswith("distill"):
            continue
        y = data["summary"]["mean_score"]
        plt.axhline(
            y,
            ls="--",
            lw=1.0,
            color=COLORS.get(tag, "#666666"),
            alpha=0.75,
            label=LABELS.get(tag, tag),
        )
    plt.xlabel("Training environment steps (millions)")
    plt.ylabel("Mean score (10 held-out seeds)")
    plt.title("PPO learning curves on 2048")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7, loc="center right")
    plt.tight_layout()
    out = out_dir / "fig_learning_curves.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"wrote {out}")


def fig_model_comparison(results_dir: Path, out_dir: Path) -> None:
    evals = main_evals(results_dir)
    if not evals:
        return
    tags = _ordered(list(evals))
    labels = [LABELS.get(t, t) for t in tags]
    means = [evals[t]["summary"]["mean_score"] for t in tags]
    errs = [
        evals[t]["summary"].get("std_score", 0.0) / math.sqrt(max(1, evals[t]["summary"]["episode_count"]))
        for t in tags
    ]
    medians = [evals[t]["summary"]["median_score"] for t in tags]
    colors = [COLORS.get(t, "#607d8b") for t in tags]

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = range(len(tags))
    ax.bar(x, means, yerr=errs, capsize=3, color=colors, alpha=0.9, label="Mean +/- SE")
    ax.scatter(x, medians, marker="D", color="black", s=18, zorder=5, label="Median")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("Final evaluation on 100 held-out seeds (2026-2125)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = out_dir / "fig_model_comparison.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"wrote {out}")


def fig_max_tile(results_dir: Path, out_dir: Path) -> None:
    evals = main_evals(results_dir)
    if not evals:
        return
    tags = _ordered(list(evals))
    tiles = sorted({int(t) for d in evals.values() for t in d["summary"]["max_tile_hist"]})
    if not tiles:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    width = 0.8 / max(1, len(tags))
    for i, tag in enumerate(tags):
        hist = {int(k): v for k, v in evals[tag]["summary"]["max_tile_hist"].items()}
        n = evals[tag]["summary"]["episode_count"]
        vals = [hist.get(t, 0) / n for t in tiles]
        xs = [j + (i - (len(tags) - 1) / 2) * width for j in range(len(tiles))]
        ax.bar(xs, vals, width=width, label=LABELS.get(tag, tag), color=COLORS.get(tag, "#607d8b"), alpha=0.9)
    ax.set_xticks(range(len(tiles)))
    ax.set_xticklabels([str(t) for t in tiles])
    ax.set_xlabel("Maximum tile reached")
    ax.set_ylabel("Fraction of episodes")
    ax.set_title("Distribution of maximum tile")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    out = out_dir / "fig_max_tile_hist.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"wrote {out}")


def fig_reach_rates(results_dir: Path, out_dir: Path) -> None:
    evals = main_evals(results_dir)
    if not evals:
        return
    tags = _ordered(list(evals))
    thresholds = [256, 512, 1024, 2048, 4096]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    width = 0.8 / max(1, len(tags))
    for i, tag in enumerate(tags):
        rates = evals[tag]["summary"]["reach_rates"]
        vals = [rates.get(str(t), 0.0) for t in thresholds]
        xs = [j + (i - (len(tags) - 1) / 2) * width for j in range(len(thresholds))]
        ax.bar(xs, vals, width=width, label=LABELS.get(tag, tag), color=COLORS.get(tag, "#607d8b"), alpha=0.9)
    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels([str(t) for t in thresholds])
    ax.set_xlabel("Tile threshold")
    ax.set_ylabel("Fraction of episodes reaching threshold")
    ax.set_title("Reach rates by tile threshold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    out = out_dir / "fig_reach_rates.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"wrote {out}")


def fig_distill_rounds(results_dir: Path, out_dir: Path) -> None:
    reports = sorted(results_dir.glob("distill_*_report.json"))
    if not reports:
        return
    plt.figure(figsize=(6.4, 3.8))
    for rep_path in reports:
        data = _load_json(rep_path)
        if not data:
            continue
        rounds = [r["round"] for r in data]
        means = [r["eval"]["mean_score"] for r in data]
        label = rep_path.stem.replace("distill_", "").replace("_report", "")
        plt.plot(rounds, means, marker="o", lw=1.8, label=f"DAgger {label}")
    plt.xlabel("Distillation round (0 = behavioural cloning)")
    plt.ylabel("Mean score (evaluation seeds)")
    plt.title("Search distillation: score per DAgger round")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out = out_dir / "fig_distill_rounds.png"
    plt.savefig(out, dpi=170)
    plt.close()
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--out-dir", default=str(FIGURES_DIR))
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_learning_curves(results_dir, out_dir)
    fig_model_comparison(results_dir, out_dir)
    fig_max_tile(results_dir, out_dir)
    fig_reach_rates(results_dir, out_dir)
    fig_distill_rounds(results_dir, out_dir)


if __name__ == "__main__":
    main()

