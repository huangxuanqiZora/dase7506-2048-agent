"""Build the frozen deployment package from an explicit list of project files."""

import hashlib
import json
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = Path("results/models/reach2048_single")
EXPECTED = "c5168d81825061e25709b3ba87b1bcce4ff16587bffbb768f0b00092eb4524d6"
PACKAGE = HERE / "2048_single_move_final.zip"


def main():
    model_path = ROOT / MODEL / "policy.pt"
    metadata = json.loads((model_path.parent / "model.json").read_text(encoding="utf-8"))
    with model_path.open("rb") as stream:
        model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if model_sha != EXPECTED or metadata["sha256"] != EXPECTED or model_path.stat().st_size != metadata["bytes"]:
        raise ValueError("Frozen model or metadata mismatch")
    modules = (
        "__init__", "benchmark_policy", "game", "paths", "baselines",
        "paired_analysis", "evaluate_llm", "llm_common", "training_io",
    )
    files = [
        MODEL / "policy.pt", MODEL / "model.json", MODEL / "LICENSE",
        Path("experiments/reach80/td_after.json"),
        Path("games/2048/baseline.py"),
        *(Path("games/2048/tile_rl") / (name + ".py") for name in ("__init__", "environment", "text")),
        *(Path("src") / (name + ".py") for name in modules),
    ]
    if PACKAGE.exists():
        raise FileExistsError(PACKAGE)
    draft = PACKAGE.with_suffix(".partial")
    with zipfile.ZipFile(draft, "x", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.write(HERE / "README.md", "README.md")
        for file in files:
            archive.write(ROOT / file, file.as_posix())
    with zipfile.ZipFile(draft) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC validation failed")
        with archive.open((MODEL / "policy.pt").as_posix()) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != EXPECTED:
                raise ValueError("Packaged weight mismatch")
    draft.rename(PACKAGE)
    print(PACKAGE)


if __name__ == "__main__":
    main()
