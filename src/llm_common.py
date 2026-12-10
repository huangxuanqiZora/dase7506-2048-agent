"""Shared helpers for the LLM policy (Qwen + LoRA) on 2048."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.paths import ENV_DIR  # noqa: F401
from src import game

from tile_rl.environment import DIRECTIONS
from tile_rl.text import format_messages, parse_action

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

_DIR_RE = re.compile(r"\b(UP|RIGHT|DOWN|LEFT)\b", re.IGNORECASE)


def build_messages(board_values: np.ndarray, mask: np.ndarray) -> list[dict[str, str]]:
    """System + user messages for one board (uses the teammate's text interface)."""
    return format_messages(board_values, mask)


def build_prompt(tokenizer, board_values: np.ndarray, mask: np.ndarray) -> str:
    messages = build_messages(board_values, mask)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_lenient(text: str) -> int | None:
    """Parse a direction, recovering from extra words (e.g. 'I choose LEFT')."""
    try:
        return parse_action(text)
    except ValueError:
        match = _DIR_RE.search(text)
        if match is None:
            return None
        return DIRECTIONS.index(match.group(1).upper())


def parse_strict(text: str) -> int | None:
    """Use the game's single-direction response contract."""
    try:
        return parse_action(text)
    except ValueError:
        return None


def load_tokenizer(model_id: str = DEFAULT_MODEL):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # Decoder-only models predict from the final input column.
    return tok


def load_model(
    model_id: str = DEFAULT_MODEL,
    adapter: str | Path | None = None,
    dtype: str = "float32",
    device: str = "cpu",
):
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.to(device)
    model.eval()
    return model


def generate_action(
    model,
    tokenizer,
    board_values: np.ndarray,
    mask: np.ndarray,
    max_new_tokens: int = 4,
) -> tuple[int | None, str]:
    """Run one greedy generation. Returns (action_or_None, raw_text)."""
    return generate_actions(model, tokenizer, [board_values], [mask], max_new_tokens)[0]


def generate_actions(model, tokenizer, boards, masks, max_new_tokens: int = 4):
    """Decode independent boards in one forward batch; expose raw text for auditing."""
    import torch

    prompts = [build_prompt(tokenizer, board, mask) for board, mask in zip(boards, masks, strict=True)]
    enc = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    generated = out[:, enc["input_ids"].shape[1]:].cpu()
    texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return [(parse_strict(text), text) for text in texts]


class Fallback:
    """Legal-move fallback used when the LLM output is missing or illegal."""

    def __init__(self, mode: str = "random", seed: int = 0):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self._heuristic = None

    def __call__(self, levels: np.ndarray, mask: np.ndarray) -> int:
        legal = [a for a in range(4) if bool(mask[a])]
        if not legal:
            return 0
        if self.mode == "heuristic":
            if self._heuristic is None:
                from src.baselines import HeuristicPolicy

                self._heuristic = HeuristicPolicy()
            values = game.levels_to_values(levels)
            action = self._heuristic.choose_action(values, {"action_mask": mask.astype(np.int8)})
            if bool(mask[action]):
                return int(action)
        return int(self.rng.choice(legal))
