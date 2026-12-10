import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config

from src.distill_policy import DistilledPolicy
from src.export_policy import BoardMoves, export
from src import game
from src.row_features import LearnedAfterstates, fit_coefficients


class DistilledPolicyTests(unittest.TestCase):
    def test_fitted_rows_match_engine_across_game_range(self):
        dynamics = LearnedAfterstates(fit_coefficients())
        rows = np.indices((13,) * 4, dtype=np.uint8).reshape(4, -1).T
        padded = np.pad(rows, ((0, -len(rows) % 4), (0, 0)))
        expected = np.concatenate([game.apply_move(board, 3)[0] for board in padded.reshape(-1, 4, 4)])
        np.testing.assert_array_equal(dynamics.row_model(torch.from_numpy(rows).float()), expected[:len(rows)])

    def test_export_preserves_actions_for_different_batch_sizes_and_masks(self):
        cfg = Qwen2Config(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                          num_key_value_heads=2, num_hidden_layers=1, head_dim=8).to_dict()
        cfg["learned_afterstate"] = True
        policy = DistilledPolicy(cfg).eval()
        policy.dynamics.coefficients.copy_(fit_coefficients())
        board = torch.tensor([[0, 2, 0, 4], [0, 0, 2, 2], [4, 0, 0, 8], [16, 2, 0, 8]])
        boards = board.repeat(6, 1, 1)
        legal = torch.cat([torch.eye(4, dtype=torch.bool), torch.ones(1, 4, dtype=torch.bool),
                           torch.zeros(1, 4, dtype=torch.bool)])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "train.pt"
            artifact = Path(directory) / "policy.pt"
            torch.save(dict(config=cfg, oriented=False, weights=policy.state_dict()), checkpoint)
            export(checkpoint, artifact)
            model = torch.jit.load(str(artifact))
            self.assertEqual(model(boards, legal)[:4].tolist(), list(range(4)))
            self.assertEqual(model(boards, legal)[-1].item(), -1)
            with torch.inference_mode():
                torch.testing.assert_close(model(boards, legal), BoardMoves(policy)(boards, legal))
