"""LLM DAgger: the student LLM plays, the teacher labels every visited state.

The new (state, teacher action) pairs are appended to an SFT JSONL so the LLM can
be retrained on its own state distribution.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR
from src import game
from src.baselines import ExpectimaxPolicy
from src.llm_data import supervised_line
from src.llm_common import Fallback, generate_actions, load_model, load_tokenizer

from tile_rl import TileEnv


@dataclass
class Sample:
    levels: np.ndarray
    mask: np.ndarray
    teacher_action: int
    executed_action: int
    used_fallback: bool

    def json_line(self) -> str:
        return supervised_line(game.levels_to_values(self.levels), self.mask, self.teacher_action)


@dataclass
class Episode:
    seed: int
    samples: list[Sample] = field(default_factory=list)
    score: int = 0


def collect_batch(seeds, student, tokenizer, teacher, max_steps, max_new_tokens):
    episodes = [Episode(seed) for seed in seeds]
    with ExitStack() as stack:
        envs = [stack.enter_context(TileEnv(max_steps=max_steps)) for _ in episodes]
        fallbacks = [Fallback(mode="random", seed=ep.seed) for ep in episodes]
        active = {i: env.reset(seed=episodes[i].seed) for i, env in enumerate(envs)}
        while active:
            slots = list(active)
            boards = [active[i][0] for i in slots]
            masks = [np.asarray(active[i][1]["action_mask"], dtype=bool) for i in slots]
            outputs = generate_actions(student, tokenizer, boards, masks, max_new_tokens)
            for i, board, mask, (action, _) in zip(slots, boards, masks, outputs, strict=True):
                levels = game.values_to_levels(board)
                label = teacher.choose_action(board, active[i][1])
                invalid = action is None or not mask[action]
                if invalid:
                    action = fallbacks[i](levels, mask)
                episodes[i].samples.append(Sample(levels, mask.copy(), label, action, bool(invalid)))
                after, _, terminated, truncated, info = envs[i].step(action)
                if terminated or truncated:
                    episodes[i].score = int(info["score"])
                    print(f"seed={episodes[i].seed} score={episodes[i].score} states={len(episodes[i].samples)}",
                          flush=True)
                    del active[i]
                else:
                    active[i] = after, info
    return episodes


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
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--episode-batch-size", type=int, default=1)
    parser.add_argument("--base-data", default=str(DATA_DIR / "llm_sft.jsonl"))
    parser.add_argument("--out-data", default=str(DATA_DIR / "llm_dagger_r1.jsonl"))
    parser.add_argument("--combined-data", default=str(DATA_DIR / "llm_combined.jsonl"))
    parser.add_argument("--out-states", type=Path, help="Save visited boards and actions to an NPZ for RL")
    args = parser.parse_args()
    if min(args.games, args.max_steps, args.max_new_tokens, args.depth, args.episode_batch_size) < 1:
        parser.error("games, max-steps, max-new-tokens, depth and episode-batch-size must be positive")

    base, out, combined = map(Path, (args.base_data, args.out_data, args.combined_data))
    outputs = [out, combined]
    if args.out_states:
        outputs.append(args.out_states)
    paths = [base, *outputs]
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("base-data and all output paths must be distinct")
    for path in outputs:
        if path.exists():
            parser.error(f"output already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    # Verify the base before starting the rollout. Normalize record boundaries
    # even if a valid last record lacks a trailing newline.
    with base.open(encoding="utf-8") as f:
        base_lines = []
        for line in f:
            if line.strip():
                json.loads(line)
                base_lines.append(line.rstrip("\r\n") + "\n")
    if not base_lines:
        parser.error(f"base dataset is empty: {base}")

    import torch

    torch.set_num_threads(args.threads)
    tokenizer = load_tokenizer(args.model_id)
    student = load_model(args.model_id, adapter=args.adapter, device=args.device, dtype=args.dtype)
    teacher = ExpectimaxPolicy(depth=args.depth)

    episodes = []
    end_seed = args.seed_start + args.games
    for start in range(args.seed_start, end_seed, args.episode_batch_size):
        seeds = range(start, min(end_seed, start + args.episode_batch_size))
        episodes.extend(collect_batch(seeds, student, tokenizer, teacher, args.max_steps, args.max_new_tokens))
    # Export in episode order regardless of how long each batched rollout lasted.
    samples = [sample for ep in episodes for sample in ep.samples]
    dagger_lines = [sample.json_line() for sample in samples]
    # Exclusive creation protects prior runs. Roll back this group of new
    # outputs together if any open or write fails.
    with ExitStack() as rollback:
        for path, base_part in ((out, []), (combined, base_lines)):
            with path.open("x", encoding="utf-8") as f:
                rollback.callback(path.unlink, missing_ok=True)
                f.writelines(base_part)
                f.writelines(dagger_lines)
        if args.out_states:
            with args.out_states.open("xb") as f:
                rollback.callback(args.out_states.unlink, missing_ok=True)
                np.savez_compressed(
                    f,
                    levels=np.asarray([s.levels for s in samples], dtype=np.uint8),
                    masks=np.asarray([s.mask for s in samples], dtype=bool),
                    actions=np.asarray([s.teacher_action for s in samples], dtype=np.int64),
                    student_actions=np.asarray([s.executed_action for s in samples], dtype=np.int64),
                    used_fallback=np.asarray([s.used_fallback for s in samples], dtype=bool),
                    episode_seeds=np.asarray([ep.seed for ep in episodes for _ in ep.samples], dtype=np.int64),
                )
        rollback.pop_all()

    print(
        f"dagger states={len(samples)} games={args.games} mean_score={np.mean([e.score for e in episodes]):.1f} "
        f"student_invalid_rate={np.mean([s.used_fallback for s in samples]):.3f} -> {out}",
        flush=True,
    )
    print(f"combined SFT data -> {combined}", flush=True)


if __name__ == "__main__":
    main()
