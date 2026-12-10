"""LoRA supervised fine-tuning of a small Qwen model to imitate the 2048 teacher."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.paths import DATA_DIR, MODELS_DIR
from src.training_io import adapter_sha256, file_sha256, reserve_output


class SFTDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_len: int = 256, limit: int | None = None):
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                self.rows.append(json.loads(line))
                if limit and len(self.rows) >= limit:
                    break
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        messages = self.rows[i]["messages"]
        prompt = self.tok.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        full = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = self.tok(full, add_special_tokens=False)["input_ids"]

        # Number of prompt tokens (assistant tokens are the labels).
        p_len = 0
        while p_len < min(len(p_ids), len(f_ids)) and p_ids[p_len] == f_ids[p_len]:
            p_len += 1

        if p_len == 0 or p_len == len(f_ids):
            raise ValueError(f"Row {i + 1} has no usable prompt/answer boundary")
        if len(f_ids) > self.max_len:
            raise ValueError(
                f"Row {i + 1} needs {len(f_ids)} tokens including the answer. "
                f"Increase --max-len above {self.max_len}."
            )
        labels = list(f_ids)
        labels[:p_len] = [-100] * p_len
        input_ids = torch.tensor(f_ids, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class PadCollator:
    def __init__(self, pad_id: int):
        self.padding = {"input_ids": pad_id, "attention_mask": 0, "labels": -100}

    def __call__(self, features: list[dict]) -> dict:
        return {
            key: pad_sequence([row[key] for row in features], batch_first=True, padding_value=value)
            for key, value in self.padding.items()
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_DIR / "llm_sft.jsonl"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", default=str(MODELS_DIR / "llm_sft_qwen05b"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--resume-adapter", default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--use-cpu", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model

    from src.llm_common import load_tokenizer

    out = Path(args.out)
    if out.exists():
        parser.error(f"--out already exists: {out}")
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model_id)
    dataset = SFTDataset(args.data, tokenizer, max_len=args.max_len, limit=args.limit)
    print(f"training examples: {len(dataset)}", flush=True)

    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)
    model.config.use_cache = False
    if args.resume_adapter:
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
    else:
        lora = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    parent_hash = adapter_sha256(args.resume_adapter) if args.resume_adapter else None
    training_args = TrainingArguments(
        output_dir=str(out / "_trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=args.logging_steps,
        save_strategy="no",
        report_to="none",
        use_cpu=args.use_cpu,
        fp16=args.fp16,
        bf16=args.bf16,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="constant_with_warmup",
        optim="adamw_torch",
        max_grad_norm=1.0,
        seed=args.seed,
    )
    reserve_output(out)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    if not trainer.is_world_process_zero():
        return
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "model_id": args.model_id,
        "examples": len(dataset),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "elapsed_sec": elapsed,
        "adapter": str(out),
        "adapter_sha256": adapter_sha256(out),
        "parent_adapter": args.resume_adapter,
        "parent_adapter_sha256": parent_hash,
        "data_sha256": file_sha256(args.data),
        "args": vars(args),
        "optimizer_steps": trainer.state.global_step,
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {elapsed:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
