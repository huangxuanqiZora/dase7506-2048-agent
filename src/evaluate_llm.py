"""Evaluate a (fine-tuned) Qwen policy on 2048 and record format/illegal rates."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from src.paths import RESULTS_DIR
from src import game
from src.llm_common import Fallback, generate_action, load_model, load_tokenizer

from tile_rl import TileEnv


def summarize(episodes: list[dict]) -> dict:
    n = len(episodes)
    scores = [e["score"] for e in episodes]
    steps = [e["steps"] for e in episodes]
    max_tiles = [e["max_tile"] for e in episodes]
    hist: dict[int, int] = {}
    for t in max_tiles:
        hist[t] = hist.get(t, 0) + 1
    reach_tiles = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    return {
        "episode_count": n,
        "mean_score": statistics.fmean(scores),
        "median_score": statistics.median(scores),
        "std_score": statistics.pstdev(scores) if n > 1 else 0.0,
        "min_score": min(scores),
        "max_score": max(scores),
        "mean_max_tile": statistics.fmean(max_tiles),
        "best_max_tile": max(max_tiles),
        "max_tile_hist": dict(sorted(hist.items())),
        "reach_rates": {
            str(t): sum(1 for e in episodes if e["max_tile"] >= t) / n for t in reach_tiles
        },
        "reach_2048_rate": sum(1 for e in episodes if e["reached_2048"]) / n,
        "truncation_rate": sum(1 for e in episodes if e["truncated"]) / n,
        "termination_rate": sum(1 for e in episodes if e["terminated"]) / n,
        "mean_steps": statistics.fmean(steps),
        "mean_score_per_step": statistics.fmean(
            e["score"] / max(1, e["steps"]) for e in episodes
        ),
        "no_op_rate": sum(e["no_op_count"] for e in episodes) / max(1, sum(steps)),
        "action_histogram": [
            sum(e["action_counts"][a] for e in episodes) for a in range(4)
        ],
    }


def run_episode(env, model, tokenizer, fallback: Fallback, seed: int, max_new_tokens: int) -> dict:
    board, info = env.reset(seed=seed)
    action_counts = [0, 0, 0, 0]
    steps = 0
    format_errors = 0
    illegal = 0
    llm_valid = 0
    gen_time = 0.0
    while True:
        mask = np.asarray(info["action_mask"], dtype=bool)
        levels = game.values_to_levels(board)
        t0 = time.perf_counter()
        action, _raw = generate_action(model, tokenizer, board, mask, max_new_tokens=max_new_tokens)
        gen_time += time.perf_counter() - t0
        if action is None:
            format_errors += 1
            action = fallback(levels, mask)
        elif not bool(mask[action]):
            illegal += 1
            action = fallback(levels, mask)
        else:
            llm_valid += 1
        action_counts[action] += 1
        steps += 1
        board, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return {
                "seed": seed,
                "score": int(info["score"]),
                "max_tile": int(info["max_tile"]),
                "reached_2048": bool(info["reached_2048"]),
                "steps": steps,
                "no_op_count": int(info["no_op_count"]),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "return": float(info["score"]),
                "action_counts": action_counts,
                "format_errors": format_errors,
                "illegal": illegal,
                "llm_valid": llm_valid,
                "gen_seconds": gen_time,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--fallback", choices=["random", "heuristic"], default="random")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    tokenizer = load_tokenizer(args.model_id)
    model = load_model(args.model_id, adapter=args.adapter, device=args.device)
    fallback = Fallback(mode=args.fallback, seed=args.start_seed)

    env = TileEnv(max_steps=args.max_steps)
    episodes = []
    t_start = time.time()
    try:
        for i in range(args.seeds):
            seed = args.start_seed + i
            ep = run_episode(env, model, tokenizer, fallback, seed, args.max_new_tokens)
            episodes.append(ep)
            print(
                f"[{i + 1}/{args.seeds}] seed={seed} score={ep['score']} tile={ep['max_tile']} "
                f"steps={ep['steps']} fmt_err={ep['format_errors']} illegal={ep['illegal']} "
                f"({time.time() - t_start:.0f}s)",
                flush=True,
            )
    finally:
        env.close()

    summary = summarize(episodes)
    total_steps = sum(e["steps"] for e in episodes)
    summary.update(
        {
            "format_error_rate": sum(e["format_errors"] for e in episodes) / max(1, total_steps),
            "illegal_rate": sum(e["illegal"] for e in episodes) / max(1, total_steps),
            "llm_valid_rate": sum(e["llm_valid"] for e in episodes) / max(1, total_steps),
            "ms_per_move": 1000.0 * sum(e["gen_seconds"] for e in episodes) / max(1, total_steps),
        }
    )
    result = {
        "policy": "llm",
        "tag": args.tag,
        "model_id": args.model_id,
        "adapter": args.adapter,
        "fallback": args.fallback,
        "max_steps": args.max_steps,
        "summary": summary,
        "episodes": episodes,
    }
    out = Path(args.out) if args.out else RESULTS_DIR / f"eval_llm_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}  (total {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
