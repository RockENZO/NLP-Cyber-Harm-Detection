"""Checkpoint checks for the BERT demos. Standard library only: torch is never imported."""

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

DEMOS = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMOS))

import fraud_detection_demo  # noqa: E402
import model_files  # noqa: E402

POINTER = (
    b"version https://git-lfs.github.com/spec/v1\n"
    b"oid sha256:abb95cb95119e314916a7b95fdf603417b4353b6ab06225d2d3e3b2f3a436524\n"
    b"size 437980180\n"
)


def make_checkpoint(root, weights):
    model_dir = Path(root) / "model"
    tokenizer_dir = Path(root) / "tokenizer"
    model_dir.mkdir()
    tokenizer_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (tokenizer_dir / "vocab.txt").write_text("[PAD]\n")
    if weights is not None:
        (model_dir / "model.safetensors").write_bytes(weights)
    return model_dir, tokenizer_dir


class CheckBertFilesTest(unittest.TestCase):
    def test_default_paths_belong_to_the_repository_not_the_working_directory(self):
        repo = DEMOS.parent
        self.assertEqual(model_files.BERT_MODEL_DIR, repo / "models" / "bert_model")
        self.assertEqual(model_files.BERT_TOKENIZER_DIR, repo / "models" / "bert_tokenizer")
        self.assertTrue((model_files.BERT_MODEL_DIR / "config.json").is_file())
        self.assertTrue((model_files.BERT_TOKENIZER_DIR / "vocab.txt").is_file())

    def test_real_weights_pass(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir, tokenizer_dir = make_checkpoint(root, b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
            self.assertEqual(
                model_files.check_bert_files(model_dir, tokenizer_dir),
                (model_dir.resolve(), tokenizer_dir.resolve()),
            )

    def test_lfs_pointer_is_refused_with_the_pull_command(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir, tokenizer_dir = make_checkpoint(root, POINTER)
            with self.assertRaisesRegex(model_files.ModelFilesError, "Git LFS pointer.*git lfs pull"):
                model_files.check_bert_files(model_dir, tokenizer_dir)

    def test_missing_weights_and_tokenizer_are_named(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir, tokenizer_dir = make_checkpoint(root, None)
            with self.assertRaisesRegex(model_files.ModelFilesError, "model.safetensors is missing"):
                model_files.check_bert_files(model_dir, tokenizer_dir)
            (model_dir / "model.safetensors").write_bytes(b"{}")
            with self.assertRaisesRegex(model_files.ModelFilesError, "vocab.txt is missing"):
                model_files.check_bert_files(model_dir, Path(root) / "absent")


class FraudDetectionDemoTest(unittest.TestCase):
    def test_pointer_exits_nonzero_before_torch_is_imported(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir, tokenizer_dir = make_checkpoint(root, POINTER)
            output = io.StringIO()
            with redirect_stdout(output):
                status = fraud_detection_demo.main(
                    ["--model-dir", str(model_dir), "--tokenizer-dir", str(tokenizer_dir)]
                )
        self.assertEqual(status, 2)
        self.assertIn("Git LFS pointer", output.getvalue())
        self.assertIsNone(fraud_detection_demo.torch)

    def test_script_runs_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir, tokenizer_dir = make_checkpoint(root, POINTER)
            result = subprocess.run(
                [sys.executable, str(DEMOS / "fraud_detection_demo.py"),
                 "--model-dir", str(model_dir), "--tokenizer-dir", str(tokenizer_dir)],
                cwd=root, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=60,
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Git LFS pointer", result.stdout)

    def test_package_imports_work_from_the_repository_root(self):
        code = (
            "import sys\n"
            "from demos.fraud_detection_demo import FraudDetectionDemo\n"
            "from demos import quick_demo\n"
            "assert 'model_files' not in sys.modules\n"
            "print(FraudDetectionDemo.__name__, quick_demo.LABELS[0])\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=DEMOS.parent,
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "FraudDetectionDemo job_scam")


if __name__ == "__main__":
    unittest.main()
