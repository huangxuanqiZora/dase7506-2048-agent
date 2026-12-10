import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import game
from src.distill_teacher import evaluate_actions, line_values
from src.reach_comparison import compare
from src.reach_search import ReachSearch


class ReachTest(unittest.TestCase):
    def test_one_ply_scores_use_supplied_rows_for_every_direction(self):
        rng = np.random.default_rng(44)
        rows = rng.integers(-20000, 20001, size=65536).astype(np.float32)
        levels = rng.integers(0, 13, (64, 4, 4), dtype=np.uint8)
        levels[rng.random(levels.shape) < 0.5] = 0
        weights = 16 ** np.arange(4, dtype=np.int64)
        expected = np.full((len(levels), 4), -np.inf)
        for i, board in enumerate(levels):
            for action in range(4):
                after, _, legal = game.apply_move(board, action)
                if legal:
                    expected[i, action] = rows[after @ weights].sum() + rows[after.T @ weights].sum()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.npy"
            np.save(path, rows)
            with ReachSearch(path, depth=1, threads=4) as engine:
                np.testing.assert_array_equal(engine.score_levels(levels), expected)
                np.testing.assert_array_equal(engine.score_levels(levels[2:3]), expected[2:3])

    def test_search_matches_reference_before_and_after_one_random_spawn(self):
        boards = np.random.default_rng(18).integers(0, 7, (17, 4, 4), dtype=np.uint8)
        boards[:, 0, :2] = 0
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.npy"
            np.save(path, line_values())
            scores, _ = evaluate_actions(boards)
            with ReachSearch(path, depth=2, threads=1) as engine:
                calculated = engine.score_levels(boards)
                np.testing.assert_array_equal(np.isfinite(calculated), np.isfinite(scores))
                # The reference accumulates scores in float32, the search in float64.
                valid = np.isfinite(scores)
                np.testing.assert_allclose(calculated[valid], scores[valid], rtol=1e-5, atol=.08)
            for board, mask in zip(boards, np.isfinite(scores)):
                np.testing.assert_array_equal(mask, [game.apply_move(board, a)[2] for a in range(4)])

    def test_paired_success_counts_and_seed_validation(self):
        seeds = [10, 11, 12, 13]
        protocol = dict(episode_splits_inclusive=dict(test=[10, 13]), max_steps=2000, target=.8)
        def episode(seed, reached):
            return dict(seed=seed, score=100, steps=50, max_tile=2048 if reached else 512,
                        reached_2048=reached, terminated=True, truncated=False, no_op_count=0)
        with tempfile.TemporaryDirectory() as temp:
            old, new = (Path(temp) / n for n in ("old.json", "new.json"))
            for path, hits in [(old, [True, False, True, False]), (new, [True, True, False, True])]:
                path.write_text(json.dumps(dict(max_steps=2000, episodes=list(map(episode, seeds, hits)))))
            result = compare(protocol, old, new)
            self.assertEqual((result["gained"], result["lost"], result["both_success"]), (2, 1, 1))
            self.assertEqual(result["improvement_percentage_points"], 25)
            self.assertFalse(result["achieved"])
            protocol["episode_splits_inclusive"]["test"] = [11, 14]
            with self.assertRaises(ValueError):
                compare(protocol, old, new)
