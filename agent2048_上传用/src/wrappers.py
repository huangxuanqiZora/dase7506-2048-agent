"""Observation encoders and reward-shaping wrappers around :class:`TileEnv`."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.paths import ENV_DIR  # noqa: F401
from src import game

from tile_rl import TileEnv

NUM_CHANNELS = 16  # channel 0 = empty, channel k = tile 2**k (k = 1..15)


def encode_levels(levels: np.ndarray) -> np.ndarray:
    """One-hot encode a level board ``(4, 4)`` into ``(16, 4, 4)`` float32."""
    levels = np.asarray(levels)
    h, w = levels.shape
    levels = np.clip(levels.astype(np.int64), 0, NUM_CHANNELS - 1)
    encoded = np.zeros((NUM_CHANNELS, h, w), dtype=np.float32)
    encoded[levels, np.arange(h)[:, None], np.arange(w)[None, :]] = 1.0
    return encoded


def encode_levels_batch(levels: np.ndarray) -> np.ndarray:
    """One-hot encode ``(N, 4, 4)`` level boards into ``(N, 16, 4, 4)`` uint8."""
    levels = np.asarray(levels)
    n, h, w = levels.shape
    levels = np.clip(levels.astype(np.int64), 0, NUM_CHANNELS - 1)
    encoded = np.zeros((n, NUM_CHANNELS, h, w), dtype=np.uint8)
    encoded[np.arange(n)[:, None, None], levels, np.arange(h)[None, :, None], np.arange(w)[None, None, :]] = 1
    return encoded


def encode_board(values: np.ndarray) -> np.ndarray:
    """One-hot encode a value board into a ``(16, 4, 4)`` float32 tensor."""
    values = np.asarray(values)
    levels = np.zeros(values.shape, dtype=np.int64)
    mask = values > 0
    if mask.any():
        levels[mask] = np.rint(np.log2(values[mask])).astype(np.int64)
    return encode_levels(levels)


class EncodeObs(gym.ObservationWrapper):
    """Turn the raw value board into the one-hot tensor consumed by the policy."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        base_shape = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(NUM_CHANNELS, *base_shape),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return encode_board(observation)


SHAPE_KEYS = ("w_empty", "w_new_max", "w_corner", "w_merge", "step_penalty")
DEFAULT_SHAPING = {
    "w_empty": 0.5,
    "w_new_max": 5.0,
    "w_corner": 0.1,
    "w_merge": 0.05,
    "step_penalty": 0.0,
}


class RewardShaping(gym.Wrapper):
    """Optionally add dense shaping terms to the sparse merge-score reward."""

    def __init__(
        self,
        env: gym.Env,
        mode: str = "score",
        reward_scale: float = 1.0,
        gamma: float = 0.995,
        w_potential: float = 0.01,
        **weights: float,
    ):
        super().__init__(env)
        if mode not in {"score", "shaped", "potential"}:
            raise ValueError("mode must be 'score', 'shaped' or 'potential'")
        self.mode = mode
        self.reward_scale = float(reward_scale)
        self.gamma = float(gamma)
        self.w_potential = float(w_potential)
        self.weights = {**DEFAULT_SHAPING, **weights}
        self._prev_max = 0
        self._prev_phi = 0.0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._prev_max = int(info.get("max_tile", 0) or 0)
        if self.mode == "potential":
            self._prev_phi = game.evaluate(game.values_to_levels(obs))
        return obs, info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.mode == "shaped":
            levels = game.values_to_levels(obs)
            new_max = int(levels.max())
            shaped = float(reward)
            shaped += self.weights["w_empty"] * float(np.count_nonzero(levels == 0))
            if new_max > self._prev_max:
                shaped += self.weights["w_new_max"] * float(new_max - self._prev_max)
            shaped += self.weights["w_corner"] * game._corner_max(levels)
            shaped += self.weights["w_merge"] * game._merge_potential(levels)
            shaped -= self.weights["step_penalty"]
            self._prev_max = max(self._prev_max, new_max)
            reward = shaped
        elif self.mode == "potential":
            levels = game.values_to_levels(obs)
            phi_next = game.evaluate(levels)
            reward = float(reward) + self.w_potential * (self.gamma * phi_next - self._prev_phi)
            self._prev_phi = phi_next
        return obs, float(reward) * self.reward_scale, terminated, truncated, info


def make_env(
    max_steps: int = 5000,
    reward_mode: str = "score",
    seed: int | None = None,
    shaping: dict[str, float] | None = None,
    encode: bool = True,
    reward_scale: float = 1.0,
    gamma: float = 0.995,
    w_potential: float = 0.01,
) -> gym.Env:
    """Build a ready-to-use environment.

    Order: ``TileEnv`` -> ``RewardShaping`` -> (``EncodeObs``).
    """
    env: gym.Env = TileEnv(max_steps=max_steps)
    env = RewardShaping(
        env,
        mode=reward_mode,
        reward_scale=reward_scale,
        gamma=gamma,
        w_potential=w_potential,
        **(shaping or {}),
    )
    if encode:
        env = EncodeObs(env)
    if seed is not None:
        env.reset(seed=seed)
    return env
