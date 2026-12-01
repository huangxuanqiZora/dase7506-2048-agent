"""Convert cached teacher/DAgger states into chat-format SFT data for Qwen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR, ENV_DIR  # noqa: F401
from src import game

from tile_rl.environment import DIRECTIONS
from tile_rl.text import format_messages


DEFAULT_FILES = [
    DATA_DIR / "teacher_d1aug_r0.npz",
    DATA_DIR / "dagger_d1aug_r1.npz",
    DATA_DIR / "dagger_d1aug_r2.npz",
]


def load_states(files: list[Path]):
    levels, actions, masks = [], [], []
    for path in files:
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=False)
        levels.append(d["levels"])
        actions.append(d["actions"])
        masks.append(d["masks"])
    if not levels:
        raise SystemExit("no cached datasets found in data/")
    return (
        np.concatenate(levels, axis=0),
        np.concatenate(actions, axis=0),
        np.concatenate(masks, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-only", action="store_true")
    parser.add_argument("--out", default=str(DATA_DIR / "llm_sft.jsonl"))
    args = parser.parse_args()

    files = [DEFAULT_FILES[0]] if args.teacher_only else DEFAULT_FILES
    levels, actions, masks = load_states(files)
    n = len(actions)
    count = min(args.max_samples, n)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(n, size=count, replace=False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i in idx:
            values = game.levels_to_values(levels[i])
            messages = format_messages(values, masks[i].astype(np.int8))
            messages = messages + [
                {"role": "assistant", "content": DIRECTIONS[int(actions[i])]}
            ]
            f.write(json.dumps({"messages": messages, "action": int(actions[i])}, ensure_ascii=False) + "\n")
    print(f"wrote {count} examples from {n} states -> {out}")


if __name__ == "__main__":
    main()
