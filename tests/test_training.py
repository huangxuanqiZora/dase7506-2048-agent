import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.llm_rl import RewardLog, reward_fn
from src.train_llm_sft import SFTDataset
from src.training_io import reserve_output


class TrainingTests(unittest.TestCase):
    def test_sft_supervises_only_answer_and_rejects_truncation(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "prompt " if add_generation_prompt else "prompt LEFT"

            def __call__(self, text, add_special_tokens):
                return {"input_ids": list(text.encode())}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.jsonl"
            path.write_text(json.dumps({"messages": [{"role": "assistant", "content": "LEFT"}]}))
            dataset = SFTDataset(path, Tokenizer(), max_len=11)
            self.assertEqual(dataset[0]["labels"].tolist(), [-100] * 7 + list(b"LEFT"))
            dataset.max_len = 7
            with self.assertRaisesRegex(ValueError, "needs 11 tokens"):
                dataset[0]

    def test_fresh_outputs_never_replace_existing_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "adapter"
            reserve_output(out)
            marker = out / "adapter_model.safetensors"
            marker.write_bytes(b"original checkpoint")
            with self.assertRaises(OSError):
                reserve_output(out)
            self.assertEqual(marker.read_bytes(), b"original checkpoint")

    def test_reward_groups_include_repeats_and_invalid_formats(self):
        levels = np.zeros((4, 4), dtype=np.uint8)
        levels[0, :2] = 1
        masks = [[False, True, True, True]] * 4
        words = ["LEFT", "I choose LEFT", "DOWN", "DOWN"]
        rewards = reward_fn(words, [levels] * 4, masks, w_potential=0)
        self.assertEqual(rewards, [4, -1, 0, 0])
        with tempfile.TemporaryDirectory() as temp:
            log = RewardLog(Path(temp) / "groups.jsonl", 2)
            log.record(0, [1, 1, 1, 1], words, rewards)
            records = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertEqual([r["rewards"] for r in records], [[4, -1], [0, 0]])
            self.assertEqual((log.groups, log.nonconstant, len(log.rows_seen)), (2, 1, 1))
