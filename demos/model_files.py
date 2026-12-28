"""Locate the bundled BERT checkpoint and refuse missing or Git LFS pointer weights.

Paths resolve from the repository, not the working directory, so the demos run
the same from the repository root, from ``demos/`` or from anywhere else. This
module imports only the standard library, so the check runs before torch loads.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BERT_MODEL_DIR = ROOT / "models" / "bert_model"
BERT_TOKENIZER_DIR = ROOT / "models" / "bert_tokenizer"
LFS_POINTER_PREFIX = b"version https://git-lfs"


class ModelFilesError(RuntimeError):
    """The checkpoint folders cannot be used for inference."""


def check_bert_files(model_dir=BERT_MODEL_DIR, tokenizer_dir=BERT_TOKENIZER_DIR):
    """Return resolved model and tokenizer folders, or raise ModelFilesError."""
    model_dir = Path(model_dir).expanduser().resolve()
    tokenizer_dir = Path(tokenizer_dir).expanduser().resolve()
    weights = model_dir / "model.safetensors"
    for path in (model_dir / "config.json", weights, tokenizer_dir / "vocab.txt"):
        if not path.is_file():
            raise ModelFilesError(f"{path} is missing")
    with weights.open("rb") as handle:
        if handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
            raise ModelFilesError(
                f"{weights} is a Git LFS pointer, not the weights; "
                'run git lfs pull --include="models/bert_model/*"'
            )
    return model_dir, tokenizer_dir
