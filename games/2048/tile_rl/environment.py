"""Numeric training interface around the upstream 2048 environment."""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium_2048.envs import TwentyFortyEightEnv


DIRECTIONS = ("UP", "RIGHT", "DOWN", "LEFT")
MAX_TILE = 2**17


class TileEnv(gym.Wrapper):
    """Expose tile values, legal moves and episode statistics."""

    def __init__(self, max_steps: int = 1000):
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        super().__init__(TwentyFortyEightEnv(size=4, max_pow=18))
        self.observation_space = spaces.Box(0, MAX_TILE, shape=(4, 4), dtype=np.int32)
        self.max_steps = max_steps
        self._steps = 0
        self._needs_reset = True
        self._action_mask = np.zeros(len(DIRECTIONS), dtype=np.int8)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _, upstream = self.env.reset(seed=seed, options=options)
        self._steps = 0
        self._needs_reset = False
        return self._format_state(upstream, terminated=False, action_legal=None)

    def step(self, action: int) -> tuple[np.ndarray, int, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before starting a new episode.")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Expected a direction ID in 0..3, got {action!r}")

        _, reward, terminated, truncated, upstream = self.env.step(int(action))
        self._steps += 1
        truncated = bool(truncated or (self._steps >= self.max_steps and not terminated))
        self._needs_reset = bool(terminated or truncated)
        board, info = self._format_state(upstream, terminated, bool(upstream["is_legal"]))
        return board, int(reward), bool(terminated), truncated, info

    def action_masks(self) -> np.ndarray:
        """Return the current MaskablePPO-compatible boolean action mask."""
        return self._action_mask.astype(bool)

    def _format_state(
        self, upstream: dict[str, Any], terminated: bool, action_legal: bool | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        levels = upstream["board"]
        board = np.left_shift(1, levels.astype(np.int32))
        board[levels == 0] = 0

        mask = np.zeros(len(DIRECTIONS), dtype=np.int8)
        if not terminated:
            for action in range(len(DIRECTIONS)):
                _, _, legal = TwentyFortyEightEnv.apply_action(levels, action)
                mask[action] = legal

        self._action_mask = mask
        max_tile = int(board.max())
        return board, {
            "action_mask": mask.copy(),
            "action_legal": action_legal,
            "score": int(upstream["total_score"]),
            "max_tile": max_tile,
            "reached_2048": max_tile >= 2048,
            "steps": self._steps,
            "no_op_count": int(upstream["illegal_count"]),
        }
