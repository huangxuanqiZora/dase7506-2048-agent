"""The eight symmetries (D4) of a 4x4 board and their action permutations."""

from __future__ import annotations

import numpy as np

# Each entry is (board_transform, perm) where perm[a] is the action that plays
# original action a on the transformed board.  Actions: 0=UP,1=RIGHT,2=DOWN,3=LEFT.
SYMMETRIES = [
    (lambda b: b, [0, 1, 2, 3]),
    (lambda b: np.rot90(b, 1), [3, 0, 1, 2]),
    (lambda b: np.rot90(b, 2), [2, 3, 0, 1]),
    (lambda b: np.rot90(b, 3), [1, 2, 3, 0]),
    (lambda b: b[:, ::-1], [0, 3, 2, 1]),
    (lambda b: b[::-1, :], [2, 1, 0, 3]),
    (lambda b: b.T, [3, 2, 1, 0]),
    (lambda b: np.rot90(b.T, 2), [1, 0, 3, 2]),
]
