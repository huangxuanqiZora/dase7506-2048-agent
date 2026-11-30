"""Unified evaluation harness for every 2048 policy (baselines, PPO, distilled)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Callable

import numpy as np

from src.paths import RESULTS_DIR
from src import game
from src.wrappers import encode_board, encode_levels

from tile_rl import TileEnv

ChooseAction = Callable[[np.ndarray, dict], int]


def run_episode(env: TileEnv, choose_action: ChooseAction, seed: int) -> dict:
    reset_hook = getattr(choose_action, "reset_episode", None)
    if callable(reset_hook):
        reset_hook(seed)
    board, info = env.reset(seed=seed)
    action_counts = [0, 0, 0, 0]
    total_reward = 0.0
    while True:
        action = int(choose_action(board, info))
        action_counts[action] += 1
        board, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            return {
                "seed": seed,
                "score": int(info["score"]),
                "max_tile": int(info["max_tile"]),
                "reached_2048": bool(info["reached_2048"]),
                "steps": int(info["steps"]),
                "no_op_count": int(info["no_op_count"]),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "return": total_reward,
                "action_counts": action_counts,
            }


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


def evaluate(
    choose_action: ChooseAction,
    seeds: list[int],
    max_steps: int = 5000,
    env: TileEnv | None = None,
) -> dict:
    own_env = env is None
    if env is None:
        env = TileEnv(max_steps=max_steps)
    try:
        episodes = [run_episode(env, choose_action, seed) for seed in seeds]
    finally:
        if own_env:
            env.close()
    return {"summary": summarize(episodes), "episodes": episodes}


# ---------------------------------------------------------------------------
# Policy adapters
# ---------------------------------------------------------------------------

def make_ppo_policy(model, deterministic: bool = True) -> ChooseAction:
    def choose_action(board: np.ndarray, info: dict) -> int:
        obs = encode_board(board)
        action, _ = model.predict(
            obs, action_masks=info["action_mask"], deterministic=deterministic
        )
        return int(action)

    return choose_action


def make_torch_policy(net, device: str = "cpu", tta: bool = False) -> ChooseAction:
    import torch
    from src.symmetry import SYMMETRIES

    def choose_action(board: np.ndarray, info: dict) -> int:
        if not tta:
            obs = torch.as_tensor(encode_board(board), device=device).unsqueeze(0)
            with torch.no_grad():
                logits = net(obs).squeeze(0)
        else:
            levels = game.values_to_levels(board)
            logits = torch.zeros(4, device=device)
            for fn, perm in SYMMETRIES:
                lv = np.ascontiguousarray(fn(levels))
                obs = torch.as_tensor(encode_levels(lv), device=device).unsqueeze(0)
                with torch.no_grad():
                    lg = net(obs).squeeze(0)
                logits = logits + lg[torch.as_tensor(perm, device=device)]
        mask = torch.as_tensor(info["action_mask"].astype(bool), device=device)
        logits = logits.masked_fill(~mask, float("-inf"))
        return int(torch.argmax(logits).item())

    return choose_action


def build_policy(args) -> ChooseAction:
    name = args.policy.lower()
    if name in {"random", "greedy", "heuristic", "expectimax"}:
        from src.baselines import get_policy

        kwargs = {}
        if name == "random":
            kwargs["seed"] = args.start_seed
        if name == "expectimax":
            kwargs["depth"] = args.depth
        return get_policy(name, **kwargs)
    if name == "ppo":
        from sb3_contrib import MaskablePPO

        if not args.model:
            raise SystemExit("--model is required for --policy ppo")
        model = MaskablePPO.load(args.model, device="cpu")
        return make_ppo_policy(model, deterministic=not args.stochastic)
    if name == "distilled":
        from src.nets import load_policy

        if not args.model:
            raise SystemExit("--model is required for --policy distilled")
        net, _ = load_policy(args.model)
        return make_torch_policy(net, tta=args.tta)
    raise SystemExit(f"unknown policy: {args.policy}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--tta", action="store_true", help="symmetry-averaged inference for distilled policies")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    choose_action = build_policy(args)
    result = evaluate(choose_action, seeds, max_steps=args.max_steps)
    result["policy"] = args.policy
    result["max_steps"] = args.max_steps
    result["model"] = args.model

    tag = args.tag or args.policy
    out = Path(args.out) if args.out else RESULTS_DIR / f"eval_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
