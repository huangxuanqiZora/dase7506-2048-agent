"""2048 board helpers shared by training, baselines and evaluation.

The upstream environment stores a board as *levels* (the exponent ``k`` of a
tile ``2**k``; ``0`` means empty).  ``TileEnv`` exposes *values* (``0, 2, 4,
...``).  This module keeps the canonical representation in levels so the fast
upstream rule engine can be reused without re-implementing the game.
"""

from __future__ import annotations

import numpy as np

from src.paths import ENV_DIR  # noqa: F401  (import for sys.path side effect)

from gymnasium_2048.envs import TwentyFortyEightEnv
from tile_rl.environment import DIRECTIONS

EMPTY_LEVEL = 0
MAX_LEVEL = 17

_apply = TwentyFortyEightEnv.apply_action
_is_terminated = TwentyFortyEightEnv.is_terminated


def values_to_levels(values: np.ndarray) -> np.ndarray:
    """Convert a value board (0, 2, 4, ...) to a level board (0, 1, 2, ...)."""
    values = np.asarray(values)
    levels = np.zeros(values.shape, dtype=np.uint8)
    mask = values > 0
    if mask.any():
        levels[mask] = np.rint(np.log2(values[mask])).astype(np.uint8)
    return levels


def levels_to_values(levels: np.ndarray) -> np.ndarray:
    """Convert a level board to a value board."""
    levels = np.asarray(levels, dtype=np.int64)
    out = np.zeros(levels.shape, dtype=np.int64)
    mask = levels > 0
    out[mask] = np.left_shift(1, levels[mask])
    return out


def legal_mask(levels: np.ndarray) -> np.ndarray:
    """Boolean mask of the four directions that change the board."""
    mask = np.zeros(4, dtype=bool)
    for action in range(4):
        _, _, legal = _apply(levels, action)
        mask[action] = bool(legal)
    return mask


def legal_actions(levels: np.ndarray) -> list[int]:
    return [a for a in range(4) if legal_mask(levels)[a]]


def apply_move(levels: np.ndarray, action: int) -> tuple[np.ndarray, int, bool]:
    """Apply a move without spawning a tile. Returns (levels, merge_score, legal)."""
    return _apply(levels, action)


def is_terminated(levels: np.ndarray) -> bool:
    return bool(_is_terminated(levels))


# ---------------------------------------------------------------------------
# Heuristic evaluation (used by greedy / expectimax baselines and teachers)
# ---------------------------------------------------------------------------

_LINE_IDX = np.array(
    [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
        [0, 4, 8, 12],
        [1, 5, 9, 13],
        [2, 6, 10, 14],
        [3, 7, 11, 15],
    ]
)


def _empty_count(levels: np.ndarray) -> int:
    return int(np.count_nonzero(levels == 0))


def _smoothness(levels: np.ndarray) -> float:
    """Penalise large differences between neighbours (ignoring empty cells)."""
    board = levels.astype(np.float64)
    total = 0.0
    total -= np.abs(np.diff(board, axis=0)).sum()
    total -= np.abs(np.diff(board, axis=1)).sum()
    return total


def _monotonicity(levels: np.ndarray) -> float:
    """Reward rows/columns that are monotone (snake-like arrangements)."""
    total = 0.0
    for idx in _LINE_IDX:
        line = levels.reshape(-1)[idx]
        increasing = np.all(np.diff(line) >= 0)
        decreasing = np.all(np.diff(line) <= 0)
        if increasing or decreasing:
            total += float(line.sum())
    return total


def _merge_potential(levels: np.ndarray) -> float:
    """Count adjacent equal tiles weighted by their level."""
    total = 0.0
    eq_h = (levels[:, :-1] == levels[:, 1:]) & (levels[:, :-1] > 0)
    eq_v = (levels[:-1, :] == levels[1:, :]) & (levels[:-1, :] > 0)
    total += float(levels[:, :-1][eq_h].sum())
    total += float(levels[:-1, :][eq_v].sum())
    return total


def _corner_max(levels: np.ndarray) -> float:
    m = int(levels.max())
    if m == 0:
        return 0.0
    corners = (levels[0, 0], levels[0, 3], levels[3, 0], levels[3, 3])
    return float(m) if m in corners else 0.0


def evaluate(levels: np.ndarray) -> float:
    """Scalar heuristic value of a board; larger is better."""
    empty = _empty_count(levels)
    max_level = int(levels.max())
    return (
        6.0 * empty
        + 1.0 * _monotonicity(levels)
        + 0.4 * _smoothness(levels)
        + 0.5 * _merge_potential(levels)
        + 3.0 * max_level
        + 2.0 * _corner_max(levels)
    )


def board_repr(levels: np.ndarray) -> str:
    values = levels_to_values(levels)
    rows = "\n".join(" ".join(f"{int(v):4d}" for v in row) for row in values)
    return rows
