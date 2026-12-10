"""Export the frozen board policy as a self-contained PyTorch inference file."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn


class BoardMoves(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, board_values, legal):
        levels = board_values.clamp_min(1).float().log2().long()
        move = self.policy(levels, legal).argmax(-1)
        return torch.where(legal.any(-1), move, -1)


@torch.inference_mode()
def export(checkpoint: Path, destination: Path):
    from src.distill_policy import load_policy
    from src.training_io import file_sha256

    model = BoardMoves(load_policy(checkpoint, device="cpu")).eval()
    rng = torch.Generator().manual_seed(573)
    # Check dynamic batches, all four action IDs, sparse boards and near-full boards.
    levels = torch.randint(0, 13, (37, 4, 4), generator=rng)
    levels[:8, :3] = 0
    boards = torch.where(levels == 0, 0, 2 ** levels)
    legal = torch.rand(37, 4, generator=rng) > 0.3
    legal[~legal.any(1), 0] = True
    legal[:4] = torch.eye(4, dtype=torch.bool)
    legal[-1] = False
    traced = torch.jit.trace(model, (boards[:2], legal[:2]), check_trace=False)
    traced = torch.jit.freeze(traced)
    for size in (1, 4, 13, 37):
        torch.testing.assert_close(traced(boards[:size], legal[:size]), model(boards[:size], legal[:size]))
    info = dict(source_sha256=file_sha256(checkpoint), actions=["UP", "RIGHT", "DOWN", "LEFT"], terminal_action=-1,
                inputs=["board_values: int64[B,4,4]", "legal: bool[B,4]"],
                learned_afterstates=model.policy.dynamics is not None,
                pretrained_block="Qwen/Qwen2.5-0.5B-Instruct, decoder layer 0, adapted for board classification",
                base_license="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as f:
        torch.jit.save(traced, f, _extra_files={"policy.json": json.dumps(info)})
    restored = torch.jit.load(str(destination)).eval()
    torch.testing.assert_close(restored(boards, legal), model(boards, legal))
    print(f"Verified {destination} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(args.checkpoint, args.destination)
