"""Checkpoint provenance and fresh output directories for training."""

import hashlib
from pathlib import Path

import torch.distributed as dist


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def adapter_sha256(path: str | Path) -> str:
    directory = Path(path)
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        if (directory / name).is_file():
            return file_sha256(directory / name)
    if not directory.exists():
        from huggingface_hub import try_to_load_from_cache

        for name in ("adapter_model.safetensors", "adapter_model.bin"):
            cached = try_to_load_from_cache(str(path), name)
            if isinstance(cached, str):
                return file_sha256(cached)
    raise FileNotFoundError(f"No adapter weights available for fingerprinting: {path}")


def reserve_output(directory: Path) -> None:
    """Reserve an entirely new directory and report conflicts to every rank."""
    distributed = dist.is_initialized()
    errors = [None]
    if not distributed or dist.get_rank() == 0:
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            errors[0] = str(error)
    if distributed:
        dist.broadcast_object_list(errors, src=0)
    if errors[0] is not None:
        raise OSError(f"Choose a fresh --out directory: {errors[0]}")
