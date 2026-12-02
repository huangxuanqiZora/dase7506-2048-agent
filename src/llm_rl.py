"""Single-step GRPO/RLVR for the 2048 LLM with a real per-move reward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset

from src.paths import DATA_DIR, MODELS_DIR
from src import game
from src.llm_common import load_tokenizer, parse_lenient

from tile_rl.text import format_messages


W_POTENTIAL = 0.01


def reward_fn(completions, levels, mask, **kwargs):
    rewards = []
    for completion, lv, m in zip(completions, levels, mask):
        if isinstance(completion, list) and completion and isinstance(completion[0], dict):
            text = completion[0].get("content", "")
        else:
            text = str(completion)
        action = parse_lenient(text)
        mask_list = [bool(x) for x in m]
        if action is None or not mask_list[action]:
            rewards.append(-1.0)
            continue
        levels_arr = np.asarray(lv, dtype=np.uint8).reshape(4, 4)
        after, score, legal = game.apply_move(levels_arr, action)
        if not legal:
            rewards.append(-1.0)
            continue
        phi_before = game.evaluate(levels_arr)
        phi_after = game.evaluate(after)
        rewards.append(float(score) + W_POTENTIAL * (phi_after - phi_before))
    return rewards


def build_dataset(path: str, tokenizer, max_samples: int, seed: int) -> Dataset:
    d = np.load(path, allow_pickle=False)
    levels, actions, masks = d["levels"], d["actions"], d["masks"]
    n = len(actions)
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
            }
        )
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_DIR / "teacher_d1aug_r0.npz"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", default=str(MODELS_DIR / "llm_rl_qwen05b"))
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
    global W_POTENTIAL
    W_POTENTIAL = args.w_potential

    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = load_tokenizer(args.model_id)
    dataset = build_dataset(args.data, tokenizer, args.samples, args.seed)
    print(f"RL prompts: {len(dataset)}", flush=True)

    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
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
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {"adapter": str(out), "samples": len(dataset), "max_steps": args.max_steps, "args": vars(args)}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
