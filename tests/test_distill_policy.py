import unittest

import torch
from transformers import Qwen2Config

from src.distill_policy import DistilledPolicy


class DistilledPolicyTest(unittest.TestCase):
    def test_rotation_permutes_actions_and_respects_mask(self):
        torch.manual_seed(7)
        cfg = Qwen2Config(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                          num_key_value_heads=2, num_hidden_layers=1)
        model = DistilledPolicy(cfg.to_dict()).eval()
        levels = torch.randint(0, 10, (3, 4, 4))
        mask = torch.tensor([[True, True, False, True]] * 3)
        with torch.no_grad():
            logits = model(levels, mask)
            rotated = model(levels.rot90(1, (-2, -1)), mask.roll(-1, 1))
        self.assertTrue((logits[:, 2] < -1e8).all())
        torch.testing.assert_close(rotated, logits.roll(-1, 1), atol=1e-5, rtol=1e-5)

    def test_structured_policy_predicts_from_current_tiles_only(self):
        from src.row_features import fit_coefficients
        cfg = Qwen2Config(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                          num_key_value_heads=2, num_hidden_layers=1).to_dict()
        model = DistilledPolicy(dict(cfg, learned_afterstate=True)).eval()
        model.dynamics.coefficients.copy_(fit_coefficients())
        levels = torch.tensor([[[0, 1, 3, 2], [0, 1, 0, 0], [0, 1, 5, 0], [0, 0, 0, 1]]])
        masks = torch.ones(1, 4, dtype=torch.bool)
        with torch.no_grad():
            logits = model(levels, masks)
            rotated = model(levels.rot90(1, (-2, -1)), masks)
        torch.testing.assert_close(rotated, logits.roll(-1, 1), atol=1e-5, rtol=1e-5)
