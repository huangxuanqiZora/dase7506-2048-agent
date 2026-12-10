"""Evaluate a frozen one-move 2048 TD policy in the project's standard game environment."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.benchmark_policy import evaluate
from src.distill_teacher import afterstates
from src.game import values_to_levels
from src.training_io import file_sha256


class TupleCPU:
    """Read-only NumPy implementation of the frozen TD action values."""

    def __init__(self, config, base, weights):
        self.base = np.asarray(base, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.radix = int(config["radix"])
        self.base_scale = np.float32(config["base_scale"])
        self.goal_bonus = np.float32(config["goal_bonus"])
        patterns = np.array(config["patterns"], dtype=np.int32)
        if self.base.shape != (65536,) or self.weights.shape != (len(patterns), self.radix ** patterns.shape[1]):
            raise ValueError("Inconsistent row or n-tuple table dimensions")
        grid = np.arange(16).reshape(4, 4)
        # Each group of eight index patterns shares a learned table.
        transforms = [np.rot90(view, k).ravel() for view in (grid, grid[:, ::-1]) for k in range(4)]
        self.indices = np.stack([view[patterns] for view in transforms], axis=1)
        self.place = self.radix ** np.arange(patterns.shape[1], dtype=np.int32)
        self.row_place = np.array([1, 16, 256, 4096], dtype=np.int32)
        self.groups = np.arange(len(patterns))[:, None]

    @classmethod
    def load(cls, checkpoint):
        import torch
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        tensors = saved["tensors"]
        return cls(saved["config"], tensors["base"].numpy(), tensors["weights"].numpy())

    def scores(self, levels):
        levels = np.asarray(levels)
        if (levels.ndim != 3 or levels.shape[1:] != (4, 4) or not np.issubdtype(levels.dtype, np.integer)
                or np.any((levels < 0) | (levels > 14))):
            raise ValueError("Expected integer rank boards [batch,4,4] with ranks 0 to 14")
        after = afterstates(levels).astype(np.int32)
        legal = (after != levels[:, None]).any(axis=(-1, -2))
        flat = after.reshape(*after.shape[:2], 16)
        piece_ranks = np.minimum(flat[..., self.indices], self.radix - 1)
        indices = piece_ranks @ self.place
        features = self.weights[self.groups, indices].reshape(*after.shape[:2], -1)
        summed = np.cumsum(features, axis=-1, dtype=np.float32)[..., -1]
        rows = self.base[after @ self.row_place]
        cols = self.base[after.swapaxes(-1, -2) @ self.row_place]
        row_value = np.cumsum(rows, axis=-1)[..., -1] + np.cumsum(cols, axis=-1)[..., -1]
        # CUDA contracts this multiply-add. Two float32 operands have an exact
        # float64 product, allowing one final rounding on the CPU.
        value = (row_value.astype(np.float64) * self.base_scale + summed).astype(np.float32)
        before = levels.astype(np.int32)
        gain = ((after << after).sum(axis=(-1, -2))
                - (before << before).sum(axis=(-1, -2))[:, None]).astype(np.float32)
        first_goal = ((before.max(axis=(-1, -2)) < 11)[:, None] & (after.max(axis=(-1, -2)) >= 11)
                      & (gain >= 2048))
        return np.where(legal, value + gain + first_goal * self.goal_bonus, -np.inf)

    def choose_batch(self, boards, masks):
        scores = self.scores(values_to_levels(boards))
        if not np.array_equal(np.isfinite(scores), masks):
            raise ValueError("Frozen CPU policy and environment legal masks differ")
        return scores.argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or min(args.games, args.max_steps, args.batch_size) < 1:
        parser.error("Use positive evaluation parameters and a fresh output path")
    if args.device == "cuda":
        from src.reach_td_kernel import TupleGPU
        model = TupleGPU.load(args.checkpoint)
    else:
        model = TupleCPU.load(args.checkpoint)
    seeds = range(args.start_seed, args.start_seed + args.games)
    started = perf_counter()
    result = evaluate(model.choose_batch, seeds, args.max_steps, args.batch_size)
    result.update(policy="frozen one-move TD greedy", search_depth=1, device=args.device,
                  start_seed=args.start_seed, seeds=args.games, batch_size=args.batch_size,
                  checkpoint=str(args.checkpoint), checkpoint_sha256=file_sha256(args.checkpoint),
                  wall_seconds=perf_counter()-started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()

