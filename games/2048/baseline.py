"""Run and evaluate a policy using the same episode seeds as the baseline."""

import argparse
import json
import os
from random import Random
from statistics import mean, median


def run_episode(env, choose_action, seed: int) -> dict:
    board, info = env.reset(seed=seed)
    while True:
        action = choose_action(board, info)
        board, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return {
                "seed": seed,
                "score": info["score"],
                "max_tile": info["max_tile"],
                "reached_2048": info["reached_2048"],
                "steps": info["steps"],
                "no_op_count": info["no_op_count"],
                "terminated": terminated,
                "truncated": truncated,
            }


def random_policy(seed: int):
    rng = Random(seed)

    def choose_action(board, info):
        legal = [i for i, allowed in enumerate(info["action_mask"]) if allowed]
        return rng.choice(legal)

    return choose_action


def summarize(episodes: list[dict]) -> dict:
    return {
        "episode_count": len(episodes),
        "mean_score": mean(episode["score"] for episode in episodes),
        "median_score": median(episode["score"] for episode in episodes),
        "max_tile": max(episode["max_tile"] for episode in episodes),
        "reach_2048_rate": mean(episode["reached_2048"] for episode in episodes),
        "truncation_rate": mean(episode["truncated"] for episode in episodes),
        "no_op_rate": sum(episode["no_op_count"] for episode in episodes)
        / sum(episode["steps"] for episode in episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026, help="First episode seed")
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0 or args.max_steps < 1:
        parser.error("episodes and max-steps must be positive and seed must be non-negative")

    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from tile_rl import TileEnv

    seeds = range(args.seed, args.seed + args.episodes)
    with TileEnv(max_steps=args.max_steps) as env:
        episodes = [run_episode(env, random_policy(seed), seed) for seed in seeds]
    print(json.dumps({
        "policy": "uniform_legal_random",
        "max_steps": args.max_steps,
        "summary": summarize(episodes),
        "episodes": episodes,
    }, indent=2))


if __name__ == "__main__":
    main()
