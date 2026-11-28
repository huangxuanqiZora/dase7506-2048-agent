"""Non-learning baselines: random, greedy, one-ply heuristic and expectimax."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from src import game

ChooseAction = Callable[[np.ndarray, dict], int]


class RandomPolicy:
    """Uniform random choice over legal moves (matches the provided baseline)."""

    name = "random"

    def __init__(self, seed: int = 2026):
        from random import Random

        self._rng = Random(seed)

    def reset_episode(self, seed: int) -> None:
        self._rng.seed(seed)

    def choose_action(self, board: np.ndarray, info: dict) -> int:
        legal = [i for i, ok in enumerate(info["action_mask"]) if ok]
        return int(self._rng.choice(legal))

    __call__ = choose_action


class GreedyPolicy:
    """One-step greedy: immediate merge score plus a small empty-cell bonus."""

    name = "greedy"

    def choose_action(self, board: np.ndarray, info: dict) -> int:
        levels = game.values_to_levels(board)
        best_action, best_val = None, -math.inf
        for action in range(4):
            after, score, legal = game.apply_move(levels, action)
            if not legal:
                continue
            val = score + 0.1 * np.count_nonzero(after == 0)
            if val > best_val:
                best_action, best_val = action, val
        return int(best_action if best_action is not None else 0)

    __call__ = choose_action


class HeuristicPolicy:
    """One-ply lookahead scored by :func:`src.game.evaluate` (no spawn model)."""

    name = "heuristic"

    def __init__(self, w_score: float = 1.0, w_eval: float = 1.0):
        self.w_score = w_score
        self.w_eval = w_eval

    def choose_action(self, board: np.ndarray, info: dict) -> int:
        levels = game.values_to_levels(board)
        best_action, best_val = None, -math.inf
        for action in range(4):
            after, score, legal = game.apply_move(levels, action)
            if not legal:
                continue
            val = self.w_score * score + self.w_eval * game.evaluate(after)
            if val > best_val:
                best_action, best_val = action, val
        return int(best_action if best_action is not None else 0)

    __call__ = choose_action


class ExpectimaxPolicy:
    """Depth-limited expectimax with a uniform-random spawn cell and 90/10 tile odds."""

    name = "expectimax"

    def __init__(self, depth: int = 1, max_cache: int = 400_000):
        self.depth = max(1, int(depth))
        self.max_cache = max_cache

    def choose_action(self, board: np.ndarray, info: dict) -> int:
        levels = game.values_to_levels(board)
        cache: dict = {}
        best_action, best_val = None, -math.inf
        for action in range(4):
            after, score, legal = game.apply_move(levels, action)
            if not legal:
                continue
            val = score + self._exp_value(after, self.depth - 1, cache)
            if val > best_val:
                best_action, best_val = action, val
        return int(best_action if best_action is not None else 0)

    __call__ = choose_action

    def _max_value(self, levels: np.ndarray, depth: int, cache: dict) -> float:
        if depth <= 0 or game.is_terminated(levels):
            return game.evaluate(levels)
        key = (levels.tobytes(), depth)
        cached = cache.get(key)
        if cached is not None:
            return cached
        best = -math.inf
        for action in range(4):
            after, score, legal = game.apply_move(levels, action)
            if not legal:
                continue
            val = score + self._exp_value(after, depth - 1, cache)
            if val > best:
                best = val
        if best == -math.inf:
            best = game.evaluate(levels)
        if len(cache) < self.max_cache:
            cache[key] = best
        return best

    def _exp_value(self, levels: np.ndarray, depth: int, cache: dict) -> float:
        empties = np.flatnonzero(levels.reshape(-1) == 0)
        if empties.size == 0 or depth < 0:
            return game.evaluate(levels)
        total = 0.0
        flat = levels.reshape(-1)
        for pos in empties:
            for level, prob in ((1, 0.9), (2, 0.1)):
                child = flat.copy()
                child[pos] = level
                total += prob * self._max_value(child.reshape(4, 4), depth, cache)
        return total / float(empties.size)


def get_policy(name: str, **kwargs) -> RandomPolicy | GreedyPolicy | HeuristicPolicy | ExpectimaxPolicy:
    name = name.lower()
    if name == "random":
        return RandomPolicy(**kwargs)
    if name == "greedy":
        return GreedyPolicy()
    if name == "heuristic":
        return HeuristicPolicy(**kwargs)
    if name == "expectimax":
        return ExpectimaxPolicy(**kwargs)
    raise ValueError(f"unknown policy: {name}")
