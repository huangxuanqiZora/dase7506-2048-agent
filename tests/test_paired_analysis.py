import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluate_llm import save_probe
from src.paired_analysis import fixed_board_comparison, paired_scores, read_probe, training_panel, validate_pair
from src.training_io import file_sha256


class PairedTests(unittest.TestCase):
    def test_training_panel_uses_only_logged_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, log = Path(tmp) / "student.npz", Path(tmp) / "reward_groups.jsonl"
            levels = np.ones((5, 4, 4), dtype=np.uint8)
            np.savez(source, levels=levels, masks=np.ones((5, 4), dtype=bool), episode_seeds=[50] * 5)
            groups = [dict(row_id=i, completions=["UP or LEFT"], rewards=[-1]) for i in [4, 1, 1]]
            log.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")
            meta = dict(data_sha256=file_sha256(source), prompt_groups=3, unique_prompt_rows=2,
                        args=dict(w_potential=0.01))
            panel = training_panel(source, log, meta, [600])
            self.assertEqual(panel["row_ids"].tolist(), [1, 4])
            with self.assertRaisesRegex(ValueError, "overlap"):
                training_panel(source, log, meta, [50])
            groups[0]["rewards"] = [100]
            log.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "logged reward"):
                training_panel(source, log, meta, [600])

    def test_seed_pairing_and_lineage(self):
        shared = dict(model_id="qwen", start_seed=601, seeds=2, max_steps=9, device="cpu", episode_batch_size=1)
        plan = dict(args={**shared, "rl_steps": 200}, dtype="float32", held_out_seeds=[601, 602])
        protocol = dict(**shared, dtype="float32", format_protocol="strict", w_potential=0.01,
                        fallback="random", do_sample=False, max_new_tokens=3, threads=4)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = []
            for name in ("parent", "child"):
                p = Path(tmp) / name
                p.mkdir()
                file = p / "adapter_model.safetensors"
                file.write_bytes(name.encode())
                checkpoints.append(dict(**protocol, adapter=str(p), adapter_sha256=file_sha256(file)))
            a, b = checkpoints
            a["episodes"] = [{"seed": 602, "score": 8}, {"seed": 601, "score": 12}]
            b["episodes"] = [{"seed": 601, "score": 16}, {"seed": 602, "score": 12}]
            meta = dict(args=dict(model_id="qwen", w_potential=0.01), optimizer_steps=200,
                        parent_adapter_sha256=a["adapter_sha256"], adapter_sha256=b["adapter_sha256"])
            validate_pair(plan, a, b, meta)
            self.assertEqual(paired_scores(a["episodes"], b["episodes"])["mean_delta_ci95"], [4, 4])
            with self.assertRaisesRegex(ValueError, "evaluated seeds"):
                validate_pair(plan, a, {**b, "episodes": [b["episodes"][0]] * 2}, meta)
            with self.assertRaisesRegex(ValueError, "adapter provenance"):
                validate_pair(plan, a, b, {**meta, "parent_adapter_sha256": b["adapter_sha256"]})
            with self.assertRaisesRegex(ValueError, "max_steps"):
                validate_pair(plan, a, {**b, "max_steps": 10}, meta)

    def test_probe_binding_and_identical_boards(self):
        board = np.array([[2, 2, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        records = [(601, 0, board, [0, 1, 1, 1], 1, "RIGHT")]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "before.npz"
            save_probe(p, records)
            before = dict(episodes=[dict(seed=601, steps=1)], probe=dict(stride=16, rows=1, sha256=file_sha256(p)))
            probe = read_probe(p, before)
            shared = fixed_board_comparison(probe, np.array([1]), np.array([1]), 0.01, np.array([1]))
            self.assertEqual(shared["by_stage"]["all"]["mean_one_step_reward_delta"], 0)
            self.assertEqual(shared["by_stage"]["all"]["action_changes"], 0)
            with self.assertRaisesRegex(ValueError, "sampled seed"):
                read_probe(p, {**before, "episodes": [dict(seed=608, steps=1)]})
            with self.assertRaisesRegex(ValueError, "digest"):
                read_probe(p, {**before, "probe": {**before["probe"], "sha256": "wrong"}})
