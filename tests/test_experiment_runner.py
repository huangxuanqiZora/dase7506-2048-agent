import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import kaggle_llm_posttrain as runner


class RunnerTests(unittest.TestCase):
    def test_failed_training_never_evaluates_or_archives_stale_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            released = root / "results/models/llm_rl_qwen05b/adapter_model.safetensors"
            released.parent.mkdir(parents=True)
            released.write_bytes(b"original")
            out = root / "paired"
            modules = []

            def fail_rl(cmd, **kwargs):
                self.assertTrue(kwargs["check"])
                modules.append(cmd[3])
                if cmd[3] == "src.llm_rl":
                    raise subprocess.CalledProcessError(1, cmd)

            with patch.object(runner, "ROOT", root), patch.object(sys, "argv", [
                "experiment", "--run-dir", str(out), "--device", "cpu"
            ]), patch.object(subprocess, "run", side_effect=fail_rl):
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.main()
                with self.assertRaises(FileExistsError):
                    runner.main()
            self.assertEqual(modules[-1], "src.llm_rl")
            self.assertNotIn("src.evaluate_llm", modules)
            self.assertFalse(out.with_suffix(".zip").exists())
            self.assertEqual(released.read_bytes(), b"original")

    def test_overlapping_seeds_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "paired"
            with patch.object(runner, "ROOT", root), patch.object(sys, "argv", [
                "experiment", "--run-dir", str(out), "--start-seed", "30000"
            ]), self.assertRaises(SystemExit):
                runner.main()
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
