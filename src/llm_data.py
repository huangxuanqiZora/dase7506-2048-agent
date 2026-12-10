"""Convert cached teacher/DAgger states into chat-format SFT data for Qwen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR, ENV_DIR  # noqa: F401
from src import game
from src.baselines import ExpectimaxPolicy

from tile_rl.environment import DIRECTIONS
from tile_rl.text import format_messages


DEFAULT_FILES = [
    DATA_DIR / "teacher_d1aug_r0.npz",
    DATA_DIR / "dagger_d1aug_r1.npz",
    DATA_DIR / "dagger_d1aug_r2.npz",
]


def supervised_line(values, mask, action: int) -> str:
    messages = format_messages(values, mask)
    messages.append({"role": "assistant", "content": DIRECTIONS[action]})
    return json.dumps({"messages": messages, "action": action}, ensure_ascii=False) + "\n"


def load_states(files: list[Path]):
    levels, actions, masks = [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as d:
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
    parser.add_argument("--teacher-only", action="store_true", help="Sample only the original teacher trajectories")
    parser.add_argument("--depth", type=int, default=1, help="Relabel sampled boards with this expectimax depth")
    parser.add_argument("--out", default=str(DATA_DIR / "llm_sft.jsonl"))
    args = parser.parse_args()
    if min(args.depth, args.max_samples) < 1:
        parser.error("--depth and --max-samples must be positive")

    files = [DEFAULT_FILES[0]] if args.teacher_only else DEFAULT_FILES
    levels, actions, masks = load_states(files)
    n = len(actions)
    count = min(args.max_samples, n)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(n, size=count, replace=False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        parser.error(f"output already exists: {out}")
    teacher = ExpectimaxPolicy(depth=args.depth)
    rows = []
    changed = 0
    for i in idx:
        values = game.levels_to_values(levels[i])
        mask = masks[i].astype(np.int8)
        action = teacher.choose_action(values, {"action_mask": mask})
        if not mask[action]:
            raise ValueError(f"teacher action conflicts with cached mask at row {i}")
        changed += int(action != actions[i])
        rows.append(supervised_line(values, mask, action))
    with out.open("x", encoding="utf-8") as f:
        f.writelines(rows)
    print(f"wrote {count} relabeled examples from {n} states ({changed} changed actions) -> {out}")


if __name__ == "__main__":
    main()
