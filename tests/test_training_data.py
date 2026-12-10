import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import game, llm_data, llm_dagger
from src.baselines import ExpectimaxPolicy


class TrainingDataTests(unittest.TestCase):
    def test_board_features(self):
        board = np.zeros((4, 4), dtype=np.uint8)
        board[0] = [1, 3, 2, 0]
        # Only the three occupied columns are monotone.
        self.assertEqual(game._monotonicity(board), 6)
        self.assertEqual(game._smoothness(board), -3)
        board[:] = 0
        board[1, 1] = 3
        self.assertEqual(game._smoothness(board), 0)
        self.assertEqual(game._monotonicity(board), 0)

    def test_relabels_sample_instead_of_copying_cached_action(self):
        board = np.array([[1, 1, 0, 0]] + [[0, 0, 0, 0]] * 3, dtype=np.uint8)
        mask = np.array([game.apply_move(board, a)[2] for a in range(4)])
        label = ExpectimaxPolicy().choose_action(game.levels_to_values(board), {"action_mask": mask})
        other = next(int(a) for a in np.flatnonzero(mask) if a != label)
        with tempfile.TemporaryDirectory() as tmp:
            cache, out = Path(tmp) / "cache.npz", Path(tmp) / "train.jsonl"
            np.savez(cache, levels=board[None, ...], masks=mask[None, ...], actions=[other])
            with patch.object(llm_data, "DEFAULT_FILES", [cache]), patch.object(
                sys, "argv", ["llm_data", "--out", str(out)]
            ):
                llm_data.main()
            self.assertEqual(json.loads(out.read_text())["action"], label)
            with np.load(cache) as source:
                self.assertEqual(source["actions"][0], other)
            with self.assertRaises(FileNotFoundError):
                llm_data.load_states([cache, Path(tmp) / "missing.npz"])

    def test_dagger_exports_visited_states_and_preserves_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, out, combined, states = (Path(tmp) / name for name in
                                           ("base.jsonl", "new.jsonl", "sub/all.jsonl", "states.npz"))
            base.write_text('{"messages":[]}', encoding="utf-8")
            argv = ["llm_dagger", "--adapter", "test", "--games", "2", "--max-steps", "2", "--episode-batch-size", "2",
                    "--base-data", str(base), "--combined-data", str(combined),
                    "--out-data", str(out), "--out-states", str(states)]
            with patch.object(sys, "argv", argv), patch.object(llm_dagger, "load_model"), patch.object(
                llm_dagger, "load_tokenizer"
            ), patch.object(llm_dagger, "generate_actions", return_value=[(None, "?")] * 2):
                llm_dagger.main()
            self.assertEqual(base.read_text(), '{"messages":[]}')
            rows = [json.loads(line) for line in combined.read_text().splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0], {"messages": []})
            with np.load(states) as data:
                np.testing.assert_array_equal(data["actions"], [r["action"] for r in rows[1:]])
                np.testing.assert_array_equal(data["episode_seeds"], [5000, 5000, 5001, 5001])
                self.assertEqual(data["levels"].shape, (4, 4, 4))
                self.assertTrue(data["masks"][np.arange(4), data["student_actions"]].all())
                self.assertTrue(data["used_fallback"].all())
                with patch.object(llm_dagger, "generate_actions", return_value=[(None, "?")]):
                    single = llm_dagger.collect_batch([5001], None, None, ExpectimaxPolicy(), 2, 4)[0]
                np.testing.assert_array_equal(data["levels"][2:], [s.levels for s in single.samples])
                np.testing.assert_array_equal(data["student_actions"][2:], [s.executed_action for s in single.samples])


if __name__ == "__main__":
    unittest.main()
