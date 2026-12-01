"""LLM DAgger: the student LLM plays, the teacher labels every visited state.

The new (state, teacher action) pairs are appended to an SFT JSONL so the LLM can
be retrained on its own state distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR
from src import game
from src.baselines import ExpectimaxPolicy
from src.llm_common import Fallback, generate_action, load_model, load_tokenizer

from tile_rl import TileEnv
from tile_rl.environment import DIRECTIONS
from tile_rl.text import format_messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--base-data", default=str(DATA_DIR / "llm_sft.jsonl"))
    parser.add_argument("--out-data", default=str(DATA_DIR / "llm_dagger_r1.jsonl"))
    parser.add_argument("--combined-data", default=str(DATA_DIR / "llm_combined.jsonl"))
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    tokenizer = load_tokenizer(args.model_id)
    student = load_model(args.model_id, adapter=args.adapter, device=args.device)
    teacher = ExpectimaxPolicy(depth=args.depth)
    fallback = Fallback(mode="random", seed=args.seed_start)

    rows = []
    fmt_err = 0
    moves = 0
    scores = []
    env = TileEnv(max_steps=args.max_steps)
    try:
        for g in range(args.games):
            seed = args.seed_start + g
            board, info = env.reset(seed=seed)
            while True:
                levels = game.values_to_levels(board)
                mask = np.asarray(info["action_mask"], dtype=bool)
                teacher_action = teacher.choose_action(board, info)
                messages = format_messages(board, mask.astype(np.int8))
                rows.append(
                    {
                        "messages": messages + [{"role": "assistant", "content": DIRECTIONS[int(teacher_action)]}],
                        "action": int(teacher_action),
                    }
                )
                action, _raw = generate_action(student, tokenizer, board, mask, max_new_tokens=args.max_new_tokens)
                moves += 1
                if action is None or not bool(mask[action]):
                    fmt_err += 1
                    action = fallback(levels, mask)
                board, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    scores.append(int(info["score"]))
                    break
            print(f"game {g + 1}/{args.games} seed={seed} score={scores[-1]} states={len(rows)}", flush=True)
    finally:
        env.close()

    out = Path(args.out_data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    combined = Path(args.combined_data)
    with combined.open("w", encoding="utf-8") as f:
        base = Path(args.base_data)
        if base.exists():
            f.write(base.read_text(encoding="utf-8"))
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"dagger states={len(rows)} games={args.games} mean_score={np.mean(scores):.1f} "
        f"student_invalid_rate={fmt_err / max(1, moves):.3f} -> {out}",
        flush=True,
    )
    print(f"combined SFT data -> {combined}", flush=True)


if __name__ == "__main__":
    main()
