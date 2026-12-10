import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src import game
from src.reach_td_eval import TupleCPU


class FrozenTDTests(unittest.TestCase):
    def test_qwen_input_preserves_the_learned_action_order(self):
        from transformers import Qwen2Config
        from src.distill_policy import DistilledPolicy
        from src.reach_td_qwen import TupleQwen
        from src.row_features import fit_coefficients

        rng = np.random.default_rng(208)
        cfg = dict(patterns=[[0,1], [4,5], [6,10], [0,5]], radix=6, base_scale=.003, goal_bonus=20000.)
        rows = rng.normal(0,100,65536).astype(np.float32)
        weights = rng.normal(0,100,(4,36)).astype(np.float32)
        config = Qwen2Config(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                             num_key_value_heads=2, num_hidden_layers=1).to_dict()
        config["learned_afterstate"] = True
        parent = DistilledPolicy(config)
        parent.dynamics.coefficients.copy_(fit_coefficients())
        model = TupleQwen(parent, dict(config=cfg,tensors=dict(base=torch.from_numpy(rows),
                                                              weights=torch.from_numpy(weights))))
        boards = rng.integers(0,11,(50,4,4),dtype=np.uint8)
        boards[:,0,0] = 0
        exact = TupleCPU(cfg,rows,weights).scores(boards)
        legal = np.isfinite(exact)
        values = model.inputs(torch.from_numpy(boards).long(),torch.from_numpy(legal)).sum(-1).numpy()
        chosen = np.where(legal,values,-np.inf).argmax(1)
        np.testing.assert_allclose(exact[np.arange(len(boards)),chosen],exact.max(1),atol=0.002)

    def test_legality_merge_and_first_goal_bonus(self):
        cfg = dict(patterns=[[0, 1]], radix=3, base_scale=0., goal_bonus=20000.)
        model = TupleCPU(cfg, np.zeros(65536), np.zeros((1, 9)))
        boards = np.array([
            [[10,10,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]],
            [[10,10,0,0],[11,0,0,0],[0,0,0,0],[0,0,0,0]],
            [[1,2,1,2],[2,1,2,1],[1,2,1,2],[2,1,2,1]],
        ], dtype=np.uint8)
        scores = model.scores(boards)
        for i, board in enumerate(boards):
            for direction in range(4):
                after, gain, legal = game.apply_move(board, direction)
                first_goal = board.max() < 11 <= after.max()
                expected = gain + 20000 * first_goal if legal else -np.inf
                self.assertEqual(scores[i, direction], expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA parity check")
    def test_cuda_float32_parity_after_checkpoint_load(self):
        from src.reach_td_kernel import TupleGPU

        rng = np.random.default_rng(315)
        model = TupleGPU([[0, 1, 4], [1, 2, 5]], radix=8,
                         base_rows=rng.normal(0, 200., 65536).astype(np.float32))
        model.weights.copy_(torch.tensor(rng.normal(0, 30., model.weights.shape),
                                         device="cuda", dtype=torch.float32))
        boards = rng.integers(0, 15, (64, 4, 4), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pt"
            model.save(path)
            np.testing.assert_array_equal(TupleCPU.load(path).scores(boards), model.scores(boards))

