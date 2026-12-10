"""Regression tests for paired, batched evaluations without loading a language model."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.evaluate_llm import Fallback, TileEnv, action_diagnostics, play_episodes, save_probe, summarize_diagnostics
from src.llm_common import parse_strict


class EvaluationTests(unittest.TestCase):
    def test_only_one_direction_is_valid(self):
        self.assertEqual(parse_strict(" left\n"), 3)
        self.assertIsNone(parse_strict("UP or LEFT"))
        self.assertIsNone(parse_strict("I choose LEFT"))

    def test_informative_rate_excludes_ties_and_forced_moves(self):
        levels = np.ones((4, 4), dtype=np.uint8)
        mask = [True, False, True, True]
        with patch("src.evaluate_llm.game.move_reward", side_effect=lambda _, a, *args, **kw: [1, 0, 2, 2][a]):
            _, c = action_diagnostics(levels, mask, 3, 0.01)
            self.assertEqual((c["informative_steps"], c["optimal_moves"]), (1, 1))
            self.assertAlmostEqual(c["uniform_expected_hits"], 2 / 3)
        with patch("src.evaluate_llm.game.move_reward", return_value=0):
            _, c = action_diagnostics(levels, mask, None, 0.01)
            self.assertEqual((c["informative_steps"], c["optimal_moves"]), (0, 0))

    def test_fallback_and_probe_replay_by_seed(self):
        def play(batch_size):
            records = []
            with ExitStack() as stack:
                envs = [stack.enter_context(TileEnv(max_steps=7)) for _ in range(batch_size)]
                with patch("src.evaluate_llm.generate_actions",
                           side_effect=lambda m, t, boards, masks, n: [(None, "UP or LEFT") for _ in boards]):
                    episodes = list(play_episodes(
                        envs, [701, 702, 703], None, None, lambda seed: Fallback("random", seed),
                        3, 0.01, records, 3,
                    ))
            episodes.sort(key=lambda ep: ep["seed"])
            for ep in episodes:
                ep.pop("gen_seconds")
            return episodes, records

        single, _ = play(1)
        batched, records = play(2)
        self.assertEqual(single, batched)
        self.assertEqual(sum(e["format_errors"] for e in batched), 21)
        self.assertEqual(summarize_diagnostics(batched)["all"]["optimal_rate"], 0.0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "probe.npz"
            save_probe(path, records)
            with self.assertRaises(FileExistsError):
                save_probe(path, records)
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data["seeds"].tolist(), [701] * 3 + [702] * 3 + [703] * 3)
                self.assertEqual(data["steps"].tolist(), [0, 3, 6] * 3)
                self.assertEqual(data["boards"].shape, (9, 4, 4))
                self.assertTrue((data["actions"] == -1).all())
                self.assertTrue((data["raw"] == "UP or LEFT").all())
