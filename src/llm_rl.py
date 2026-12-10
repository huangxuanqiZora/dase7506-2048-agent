"""Single-step GRPO/RLVR for the 2048 LLM with a real per-move reward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from src.paths import DATA_DIR, MODELS_DIR
from src import game
from src.llm_common import load_tokenizer, parse_strict
from src.training_io import adapter_sha256, file_sha256, reserve_output

from tile_rl.text import format_messages


def response_text(completion):
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return str(completion)


def reward_fn(completions, levels, mask, w_potential=0.01, **kwargs):
    rewards = []
    for completion, lv, m in zip(completions, levels, mask, strict=True):
        action = parse_strict(response_text(completion))
        if action is None or not m[action]:
            rewards.append(-1.0)
            continue
        levels_arr = np.asarray(lv, dtype=np.uint8).reshape(4, 4)
        rewards.append(game.move_reward(levels_arr, action, w_potential))
    return rewards


def build_dataset(path: str, tokenizer, max_samples: int, seed: int):
    from datasets import Dataset

    with np.load(path, allow_pickle=False) as data:
        levels, masks = data["levels"], data["masks"]
    n = len(levels)
    if n == 0 or max_samples < 1 or masks.shape != (n, 4) or levels.shape != (n, 4, 4):
        raise ValueError(f"Invalid sample budget or cache dimensions for {path}")
    idx = np.random.default_rng(seed).choice(n, size=min(max_samples, n), replace=False)
    rows = []
    for i in idx:
        lv = levels[i]
        values = game.levels_to_values(lv)
        messages = format_messages(values, masks[i].astype(np.int8))
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append(
            {
                "prompt": prompt,
                "levels": lv.reshape(-1).tolist(),
                "mask": masks[i].astype(int).tolist(),
                "row_id": int(i),
            }
        )
    return Dataset.from_list(rows)


class RewardLog:
    """Retain actual generation groups in TRL sampler order, before batch shuffling."""

    def __init__(self, path: Path, group_size: int):
        self.path = path
        self.group_size = group_size
        self.groups = 0
        self.nonconstant = 0
        self.rows_seen = set()

    def record(self, step, row_ids, completions, rewards):
        samples = list(zip(row_ids, map(response_text, completions), rewards, strict=True))
        if dist.is_initialized():
            shards = [None] * dist.get_world_size()
            dist.all_gather_object(shards, samples)
            if dist.get_rank() != 0:
                return
            samples = [sample for shard in shards for sample in shard]
        with self.path.open("a", encoding="utf-8") as stream:
            for start in range(0, len(samples), self.group_size):
                group = samples[start : start + self.group_size]
                idx = group[0][0]
                if len(group) != self.group_size or any(row[0] != idx for row in group):
                    raise ValueError("TRL generation batch contains a split or unordered prompt group")
                values = [row[2] for row in group]
                record = dict(step=step, row_id=idx, completions=[row[1] for row in group], rewards=values)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.groups += 1
                self.rows_seen.add(idx)
                self.nonconstant += int(np.ptp(np.asarray(values, dtype=np.float32)) > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_DIR / "teacher_d1aug_r0.npz"),
                        help="NPZ with levels and masks, preferably from the current student rollouts")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", default=str(MODELS_DIR / "llm_rl_new"))
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--w-potential", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--use-cpu", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        parser.error(f"--out already exists: {out}")

    from transformers import AutoModelForCausalLM, set_seed
    from peft import PeftModel
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model_id)
    dataset = build_dataset(args.data, tokenizer, args.samples, args.seed)
    print(f"RL prompts: {len(dataset)}", flush=True)

    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    parent_hash = adapter_sha256(args.adapter)
    cfg = GRPOConfig(
        output_dir=str(out / "_trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_new_tokens,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        fp16=args.fp16,
        bf16=args.bf16,
        use_cpu=args.use_cpu,
        gradient_checkpointing=False,
        use_vllm=False,
        beta=0.0,
        temperature=args.temperature,
        remove_unused_columns=False,
        seed=args.seed,
    )
    reserve_output(out)
    reward_log = RewardLog(out / "reward_groups.jsonl", args.num_generations)

    def logged_reward(completions, levels, mask, row_id, **kwargs):
        rewards = reward_fn(completions, levels, mask, w_potential=args.w_potential)
        state = kwargs.get("trainer_state")
        reward_log.record(getattr(state, "global_step", None), row_id, completions, rewards)
        return rewards

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=logged_reward,
        args=cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    if not trainer.is_world_process_zero():
        return
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "adapter": str(out), "adapter_sha256": adapter_sha256(out),
        "parent_adapter": args.adapter, "parent_adapter_sha256": parent_hash,
        "data_sha256": file_sha256(args.data),
        "samples": len(dataset), "max_steps": args.max_steps, "args": vars(args),
        "optimizer_steps": trainer.state.global_step,
        "prompt_groups": reward_log.groups,
        "unique_prompt_rows": len(reward_log.rows_seen),
        "nonconstant_reward_groups": reward_log.nonconstant,
        "completion_count": reward_log.groups * args.num_generations,
    }
    (out / "trainer_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
