"""Evaluate a (fine-tuned) Qwen policy on 2048 and record format/illegal rates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import statistics
import time
from pathlib import Path

import numpy as np

from src.paths import RESULTS_DIR
from src import game
from src.llm_common import Fallback, generate_actions, load_model, load_tokenizer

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


def action_diagnostics(levels, mask, action, w_potential):
    """Compare the model's own move with every legal move on its pre-move board."""
    legal = np.flatnonzero(mask)
    phi = game.evaluate(levels)
    rewards = {
        int(a): game.move_reward(levels, int(a), w_potential, phi_before=phi)
        for a in legal
    }
    best = max(rewards.values())
    optimal = {a for a, value in rewards.items() if abs(best - value) <= 1e-7}
    informative = len(optimal) < len(legal)
    valid = action in rewards
    counts = Counter(
        steps=1, legal_model_moves=int(valid), optimal_moves=int(action in optimal),
        informative_steps=int(informative),
        informative_optimal_moves=int(informative and action in optimal),
        uniform_expected_hits=len(optimal) / len(legal),
        reward_regret=best - rewards[action] if valid else 0.0,
        model_reward=rewards[action] if valid else -1.0,
    )
    max_tile = int(2 ** int(levels.max()))
    stage = "below_128" if max_tile < 128 else "128_to_511" if max_tile < 512 else "512_plus"
    return stage, counts


def summarize_diagnostics(episodes):
    counts = defaultdict(Counter)
    for episode in episodes:
        for stage, values in episode["reward_diagnostics"].items():
            counts[stage].update(values)
            counts["all"].update(values)
    result = {}
    for stage, c in counts.items():
        result[stage] = {
            **c,
            "optimal_rate": c["optimal_moves"] / c["steps"],
            "mean_model_reward": c["model_reward"] / c["steps"],
            "uniform_legal_optimal_rate": c["uniform_expected_hits"] / c["steps"],
            "informative_optimal_rate": (
                c["informative_optimal_moves"] / c["informative_steps"] if c["informative_steps"] else None
            ),
            "mean_reward_regret_valid": (
                c["reward_regret"] / c["legal_model_moves"] if c["legal_model_moves"] else None
            ),
        }
    return result


class Episode:
    def __init__(self, env, seed, fallback):
        self.env = env
        self.seed = seed
        self.fallback = fallback
        self.board, self.info = env.reset(seed=seed)
        self.action_counts = [0] * 4
        self.format_errors = self.illegal = self.llm_valid = 0
        self.gen_seconds = 0.0
        self.diagnostics = defaultdict(Counter)
        self.invalid_examples = []

    def step(self, action, raw_text, w_potential):
        mask = np.asarray(self.info["action_mask"], dtype=bool)
        levels = game.values_to_levels(self.board)
        stage, counts = action_diagnostics(levels, mask, action, w_potential)
        self.diagnostics[stage].update(counts)
        if action is None or not mask[action]:
            self.format_errors += int(action is None)
            self.illegal += int(action is not None)
            if len(self.invalid_examples) < 3:
                self.invalid_examples.append({"board": self.board.tolist(), "mask": mask.tolist(), "raw": raw_text})
            action = self.fallback(levels, mask)
        else:
            self.llm_valid += 1
        self.action_counts[action] += 1
        self.board, _, terminated, truncated, self.info = self.env.step(action)
        if not (terminated or truncated):
            return None
        return {
            "seed": self.seed,
            "score": int(self.info["score"]), "return": float(self.info["score"]),
            "max_tile": int(self.info["max_tile"]), "reached_2048": bool(self.info["reached_2048"]),
            "steps": sum(self.action_counts), "no_op_count": int(self.info["no_op_count"]),
            "terminated": bool(terminated), "truncated": bool(truncated),
            "action_counts": self.action_counts, "format_errors": self.format_errors,
            "illegal": self.illegal, "llm_valid": self.llm_valid,
            "gen_seconds": self.gen_seconds, "reward_diagnostics": dict(self.diagnostics),
            "invalid_examples": self.invalid_examples,
        }


def play_episodes(envs, seeds, model, tokenizer, fallback_for_seed, max_new_tokens, w_potential,
                  probe_records=None, probe_stride=16):
    """Reuse each freed slot for the next seed while the other games continue."""
    seeds = iter(seeds)
    active = [Episode(env, seed, fallback_for_seed(seed)) for env, seed in zip(envs, seeds)]
    while active:
        started = time.perf_counter()
        moves = generate_actions(
            model, tokenizer, [e.board for e in active], [e.info["action_mask"] for e in active], max_new_tokens
        )
        per_game = (time.perf_counter() - started) / len(active)
        next_batch = []
        for episode, (action, raw) in zip(active, moves, strict=True):
            episode.gen_seconds += per_game
            step = sum(episode.action_counts)
            if probe_records is not None and step % probe_stride == 0:
                probe_records.append((
                    episode.seed, step, episode.board.copy(), episode.info["action_mask"].copy(),
                    action if action is not None else -1, raw,
                ))
            finished = episode.step(action, raw, w_potential)
            if finished is None:
                next_batch.append(episode)
            else:
                yield finished
                seed = next(seeds, None)
                if seed is not None:
                    next_batch.append(Episode(episode.env, seed, fallback_for_seed(seed)))
        active = next_batch


def run_episode(env, model, tokenizer, fallback: Fallback, seed: int, max_new_tokens: int) -> dict:
    return next(play_episodes([env], [seed], model, tokenizer, lambda _: fallback, max_new_tokens, 0.01))


def save_probe(path, records):
    records.sort(key=lambda r: (r[0], r[1]))
    seeds, steps, boards, masks, actions, raw = zip(*records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(
            f, boards=np.asarray(boards, dtype=np.int32), masks=np.asarray(masks, dtype=bool),
            seeds=np.asarray(seeds, dtype=np.int64), steps=np.asarray(steps, dtype=np.int32),
            actions=np.asarray(actions, dtype=np.int8), raw=np.asarray(raw, dtype=str),
        )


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
    parser.add_argument("--episode-batch-size", type=int, default=1)
    parser.add_argument("--probe-out", type=Path, help="Save sampled pre-move boards and original replies to a new NPZ.")
    parser.add_argument("--probe-stride", type=int, default=16)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--w-potential", type=float, default=0.01)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if min(args.seeds, args.episode_batch_size, args.max_new_tokens, args.max_steps, args.probe_stride) < 1:
        parser.error("seeds, episode-batch-size, max-new-tokens, max-steps and probe-stride must be positive")
    if args.start_seed < 0 or not np.isfinite(args.w_potential):
        parser.error("start-seed must be nonnegative and w-potential must be finite")
    out = Path(args.out) if args.out else RESULTS_DIR / f"eval_llm_{args.tag}.json"
    if out.exists():
        parser.error(f"output already exists: {out}")
    if args.probe_out and (args.probe_out.exists() or args.probe_out.resolve() == out.resolve()):
        parser.error("probe-out must be a distinct new file")
    out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from src.training_io import adapter_sha256, file_sha256

    torch.set_num_threads(args.threads)
    tokenizer = load_tokenizer(args.model_id)
    model = load_model(args.model_id, adapter=args.adapter, device=args.device, dtype=args.dtype)
    weights_hash = adapter_sha256(args.adapter) if args.adapter else None

    seeds = range(args.start_seed, args.start_seed + args.seeds)
    episodes = []
    probe_records = [] if args.probe_out else None
    t_start = time.time()
    with ExitStack() as stack:
        envs = [
            stack.enter_context(TileEnv(max_steps=args.max_steps))
            for _ in range(min(args.episode_batch_size, args.seeds))
        ]
        for ep in play_episodes(
            envs, seeds, model, tokenizer, lambda seed: Fallback(args.fallback, seed),
            args.max_new_tokens, args.w_potential, probe_records, args.probe_stride,
        ):
            episodes.append(ep)
            print(
                f"[{len(episodes)}/{args.seeds}] seed={ep['seed']} score={ep['score']} tile={ep['max_tile']} "
                f"steps={ep['steps']} fmt_err={ep['format_errors']} illegal={ep['illegal']} "
                f"({time.time() - t_start:.0f}s)", flush=True
            )
    episodes.sort(key=lambda e: e["seed"])

    summary = summarize(episodes)
    total_steps = sum(e["steps"] for e in episodes)
    summary.update(
        {
            "reward_diagnostics": summarize_diagnostics(episodes),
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
        "adapter_sha256": weights_hash,
        "format_protocol": "exact direction, ignoring case and surrounding whitespace",
        "start_seed": args.start_seed, "seeds": args.seeds, "device": args.device, "dtype": args.dtype,
        "threads": args.threads,
        "max_new_tokens": args.max_new_tokens, "episode_batch_size": args.episode_batch_size,
        "w_potential": args.w_potential, "do_sample": False,
        "fallback": args.fallback,
        "max_steps": args.max_steps,
        "summary": summary,
        "episodes": episodes,
    }
    if args.probe_out:
        save_probe(args.probe_out, probe_records)
        result["probe"] = {"path": str(args.probe_out), "stride": args.probe_stride,
                           "rows": len(probe_records), "sha256": file_sha256(args.probe_out)}
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out}  (total {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
