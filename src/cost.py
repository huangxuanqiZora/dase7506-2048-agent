"""Measure per-move inference cost of each policy on a fixed board sample."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR, RESULTS_DIR
from src import game

from tile_rl import TileEnv


def sample_levels(n: int, seed: int = 0) -> np.ndarray:
    path = DATA_DIR / "teacher_d1_r0.npz"
    if path.exists():
        levels = np.load(path, allow_pickle=False)["levels"]
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(levels), size=min(n, len(levels)), replace=False)
        return levels[idx]
    env = TileEnv(max_steps=5000)
    out = []
    try:
        board, info = env.reset(seed=2026)
        while len(out) < n:
            out.append(game.values_to_levels(board))
            legal = [a for a, ok in enumerate(info["action_mask"]) if ok]
            action = int(np.random.default_rng(len(out)).choice(legal))
            board, _, term, trunc, info = env.step(action)
            if term or trunc:
                board, info = env.reset(seed=2026 + len(out))
    finally:
        env.close()
    return np.stack(out)


def build_policies(args):
    from src.baselines import RandomPolicy, GreedyPolicy, HeuristicPolicy, ExpectimaxPolicy
    from src.evaluate import make_ppo_policy, make_torch_policy
    from src.nets import load_policy

    policies = {
        "random": RandomPolicy(),
        "greedy": GreedyPolicy(),
        "heuristic": HeuristicPolicy(),
        "expectimax_d1": ExpectimaxPolicy(depth=1),
    }
    if args.distilled and Path(args.distilled).exists():
        net, _ = load_policy(args.distilled)
        policies["distilled"] = make_torch_policy(net)
    if args.ppo and Path(args.ppo).exists():
        from sb3_contrib import MaskablePPO

        policies["ppo"] = make_ppo_policy(MaskablePPO.load(args.ppo, device="cpu"))
    return policies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distilled", default=str(RESULTS_DIR / "models" / "distill_d1_r2.pt"))
    parser.add_argument("--ppo", default=str(RESULTS_DIR / "checkpoints" / "ppo_score_5m" / "best.zip"))
    parser.add_argument("--out", default=str(RESULTS_DIR / "inference_cost.json"))
    args = parser.parse_args()

    levels = sample_levels(args.boards, args.seed)
    values = [game.levels_to_values(b) for b in levels]
    masks = [game.legal_mask(b).tolist() for b in levels]
    print(f"timing on {len(levels)} boards")

    policies = build_policies(args)
    results = {}
    for name, choose in policies.items():
        for b, m in zip(values, masks):
            choose(b, {"action_mask": np.asarray(m, dtype=np.int8)})
        t0 = time.perf_counter()
        for b, m in zip(values, masks):
            choose(b, {"action_mask": np.asarray(m, dtype=np.int8)})
        dt = (time.perf_counter() - t0) / len(values) * 1000.0
        results[name] = dt
        print(f"  {name:15s} {dt:8.3f} ms/move")

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
