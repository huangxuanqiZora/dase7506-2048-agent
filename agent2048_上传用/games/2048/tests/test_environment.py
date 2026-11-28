import os
import unittest

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import numpy as np

from baseline import random_policy, run_episode
from tile_rl import TileEnv
from tile_rl.text import format_messages, parse_action


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = TileEnv()
        self.addCleanup(self.env.close)
        self.env.reset(seed=17)

    def test_initial_board_and_spaces(self):
        board, info = self.env.reset(seed=17)
        self.assertTrue(self.env.observation_space.contains(board))
        self.assertEqual(np.count_nonzero(board), 2)
        self.assertTrue(np.isin(board, [0, 2, 4]).all())
        self.assertEqual(info["score"], 0)
        self.assertIsNone(info["action_legal"])
        self.assertEqual(info["max_tile"], board.max())

    def test_same_seed_replays_the_same_episode(self):
        first = run_episode(self.env, random_policy(24), seed=24)
        second = run_episode(self.env, random_policy(24), seed=24)
        self.assertEqual(first, second)
        self.assertTrue(first["terminated"])
        self.assertEqual(first["no_op_count"], 0)

    def test_merges_in_all_four_directions(self):
        for action, destinations in (
            (0, [(0, 1), (1, 1)]),
            (1, [(1, 2), (1, 3)]),
            (2, [(2, 1), (3, 1)]),
            (3, [(1, 0), (1, 1)]),
        ):
            with self.subTest(action=action):
                self.env.reset(seed=17)
                levels = self.env.unwrapped.board
                levels.fill(0)
                if action in (0, 2):
                    levels[:, 1] = 2
                else:
                    levels[1, :] = 2
                board, reward, terminated, truncated, info = self.env.step(action)
                self.assertEqual(reward, 16)
                self.assertEqual(info["score"], 16)
                self.assertEqual(np.count_nonzero(board), 3)
                for row, col in destinations:
                    self.assertEqual(board[row, col], 8)
                self.assertTrue(info["action_legal"])
                self.assertFalse(terminated or truncated)

    def test_no_op_preserves_board_and_spawn_rng(self):
        self.env.unwrapped.board.fill(0)
        self.env.unwrapped.board[0, 0] = 1
        rng_before = self.env.unwrapped.np_random.bit_generator.state
        board, reward, terminated, truncated, info = self.env.step(0)
        self.assertEqual(np.count_nonzero(board), 1)
        self.assertEqual(board[0, 0], 2)
        self.assertEqual(reward, 0)
        self.assertFalse(terminated or truncated or info["action_legal"])
        self.assertEqual(info["no_op_count"], 1)
        np.testing.assert_array_equal(info["action_mask"], [0, 1, 1, 0])
        info["action_mask"].fill(0)
        np.testing.assert_array_equal(self.env.action_masks(), [False, True, True, False])
        self.assertEqual(self.env.unwrapped.np_random.bit_generator.state, rng_before)

    def test_full_board_can_still_have_moves(self):
        self.env.unwrapped.board[:] = [
            [3, 3, 4, 5],
            [4, 5, 6, 7],
            [5, 6, 7, 8],
            [6, 7, 8, 9],
        ]
        _, _, terminated, _, info = self.env.step(0)
        self.assertFalse(terminated)
        np.testing.assert_array_equal(info["action_mask"], [0, 1, 0, 1])

    def test_termination_after_spawn_and_reset_requirement(self):
        self.env.unwrapped.board[:] = [
            [0, 3, 4, 5],
            [4, 5, 6, 7],
            [5, 6, 7, 8],
            [6, 7, 8, 9],
        ]
        _, _, terminated, truncated, info = self.env.step(3)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        np.testing.assert_array_equal(info["action_mask"], [0, 0, 0, 0])
        with self.assertRaises(gym.error.ResetNeeded):
            self.env.step(3)

    def test_2048_is_an_evaluation_metric(self):
        self.env.unwrapped.board.fill(0)
        self.env.unwrapped.board[0, :2] = 10
        _, reward, terminated, truncated, info = self.env.step(3)
        self.assertEqual(reward, 2048)
        self.assertEqual(info["max_tile"], 2048)
        self.assertTrue(info["reached_2048"])
        self.assertFalse(terminated or truncated)

    def test_time_limit_is_truncation(self):
        with TileEnv(max_steps=1) as env:
            board, info = env.reset(seed=17)
            action = random_policy(17)(board, info)
            _, _, terminated, truncated, info = env.step(action)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertTrue(info["action_mask"].any())
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(action)

    def test_illegal_action_ids_and_returned_board(self):
        for action in (-1, 4, True, 1.2, "UP"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.env.step(action)
        board, info = self.env.reset(seed=17)
        board.fill(-1)
        _, _, _, _, result = self.env.step(int(np.flatnonzero(info["action_mask"])[0]))
        self.assertEqual(result["steps"], 1)
        self.assertGreaterEqual(result["max_tile"], 2)

    def test_text_contract(self):
        board, _ = self.env.reset(seed=17)
        messages = format_messages(board, [1, 0, 1, 0])
        self.assertTrue(messages[-1]["content"].endswith("Legal moves: UP, DOWN"))
        self.assertEqual(parse_action(" right\n"), 1)
        for response in ("", "I choose RIGHT", "UP\nDOWN"):
            with self.subTest(response=response), self.assertRaises(ValueError):
                parse_action(response)
        with self.assertRaises(ValueError):
            format_messages(board, [0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
