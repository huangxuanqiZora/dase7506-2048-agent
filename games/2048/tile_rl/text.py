"""Format an observation for a chat model and validate its action."""

from collections.abc import Sequence

import numpy as np

from .environment import DIRECTIONS


def format_messages(board: np.ndarray, mask: Sequence[int]) -> list[dict[str, str]]:
    legal = ", ".join(direction for direction, allowed in zip(DIRECTIONS, mask, strict=True) if allowed)
    if not legal:
        raise ValueError("This board has no legal move.")
    rows = "\n".join(" ".join(str(int(tile)) for tile in row) for row in board)
    return [
        {
            "role": "system",
            "content": (
                "Choose one move for a sliding-tile puzzle. Equal tiles merge when "
                "they meet, and each tile can merge at most once per move. "
                "After a move that changes the board, one random tile appears. "
                "Try to maximize the total merge score. Reply with exactly one "
                "listed direction in English and no extra text."
            ),
        },
        {"role": "user", "content": f"Board (0 means empty):\n{rows}\nLegal moves: {legal}"},
    ]


def parse_action(response: str) -> int:
    """Parse one direction. A recognized direction may still be a no-op."""
    direction = response.strip().upper()
    if direction not in DIRECTIONS:
        raise ValueError("Expected exactly UP, RIGHT, DOWN, or LEFT.")
    return DIRECTIONS.index(direction)
