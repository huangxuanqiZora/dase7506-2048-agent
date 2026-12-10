"""Distill a board policy by fine-tuning a single Qwen2 decoder block on four legal-masked moves."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from src.training_io import file_sha256


class DistilledPolicy(nn.Module):
    def __init__(self, config, oriented=False):
        super().__init__()
        cfg = Qwen2Config.from_dict(config)
        cfg._attn_implementation = "eager"
        width = cfg.hidden_size
        board = np.arange(16).reshape(4, 4)
        self.register_buffer("rotations", torch.tensor(np.stack([np.rot90(board, k) for k in range(4)])))
        self.register_buffer("ranks", torch.arange(18))
        self.register_buffer("pairs", torch.triu_indices(4, 4, offset=1))
        self.dynamics = None
        if config.get("learned_afterstate", False):
            from src.row_features import LearnedAfterstates
            self.dynamics = LearnedAfterstates()
            self.project = nn.Linear(7, width)
        else:
            self.line = nn.Sequential(nn.Linear(4 * 18 + 4 + 6 * 2, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU())
            self.project = nn.Linear(8 * 96, width)
        self.direction = nn.Parameter(torch.zeros(1, 4, width)) if oriented else None
        self.block = Qwen2DecoderLayer(cfg, layer_idx=0)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 1)
        self.register_buffer("rotary_cos", torch.ones(1, 4, width // cfg.num_attention_heads))

    def board_inputs(self, levels):
        views = levels.flatten(1)[:, self.rotations]
        lines = torch.cat((views, views.transpose(-1, -2)), dim=-2)
        onehot = (lines.unsqueeze(-1) == self.ranks).flatten(-2)
        diff = lines[..., self.pairs[0]] - lines[..., self.pairs[1]]
        encoded = self.line(torch.cat((onehot, lines / 12, diff.sign(), diff / 12), dim=-1))
        return self.project(encoded.flatten(-2))

    def forward(self, levels, masks):
        if self.dynamics is None:
            inputs = self.board_inputs(levels)
        else:
            values = self.dynamics(levels)
            centered = values - (values * masks.unsqueeze(-1)).sum(1, keepdim=True) / masks.sum(1)[:, None, None]
            merge = values[..., 0]
            slack = merge.masked_fill(~masks, -1e9).amax(1, keepdim=True) - merge
            features = torch.cat((slack.clamp_min(0).log1p().unsqueeze(-1), centered[..., 1:] / 8), -1)
            inputs = self.project(features)
        if self.direction is not None:
            inputs = inputs + self.direction
        # The four tokens are alternative orientations of the current board. Give each
        # access to all four and use the identity rotary transform (no preferred index).
        cos = self.rotary_cos.to(inputs.dtype)
        hidden = self.block(inputs, position_embeddings=(cos, torch.zeros_like(cos)))
        return self.readout(self.norm(hidden)).squeeze(-1).float().masked_fill(~masks, -1e9)

    @torch.inference_mode()
    def choose_batch(self, boards, masks):
        levels = np.log2(np.maximum(np.asarray(boards), 1)).astype(np.int64)
        device = self.rotations.device
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = self(torch.as_tensor(levels, device=device), torch.as_tensor(masks, device=device, dtype=torch.bool))
        return logits.argmax(1).cpu().numpy()


def load_policy(path, device="cuda"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = DistilledPolicy(data["config"], data["oriented"])
    model.load_state_dict(data["weights"])
    return model.to(device).eval()


def initialize(model, base, adapter):
    from safetensors import safe_open
    meta = json.loads((adapter / "adapter_config.json").read_text())
    scale = meta["lora_alpha"] / meta["r"]
    merged = {}
    with safe_open(str(base / "model.safetensors"), framework="pt") as weights, safe_open(
        str(adapter / "adapter_model.safetensors"), framework="pt"
    ) as lora:
        for name in model.block.state_dict():
            key = f"model.layers.0.{name}"
            value = weights.get_tensor(key).float()
            prefix = "base_model.model." + key.removesuffix(".weight")
            if name.endswith(".weight") and prefix + ".lora_A.weight" in lora.keys():
                value += scale * (lora.get_tensor(prefix + ".lora_B.weight").float()
                                  @ lora.get_tensor(prefix + ".lora_A.weight").float())
            merged[name] = value
    model.block.load_state_dict(merged)


def read_data(path):
    with np.load(path, allow_pickle=False) as data:
        levels, masks, labels = (torch.from_numpy(data[key]).cuda() for key in ("levels", "masks", "actions"))
        targets = torch.from_numpy(data["targets"]).float().cuda() if "targets" in data else F.one_hot(labels.long(), 4).float()
    return levels.long(), masks.bool(), labels.long(), targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "dev", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path(".runtime/qwen_base"))
    p.add_argument("--adapter", type=Path, default=Path("experiments/paired_20261210/rl"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--student-data", type=Path, help="Mix one quarter student-visited, teacher-labeled boards.")
    p.add_argument("--oriented", action="store_true", help="Allow different direction priors for an asymmetric teacher.")
    p.add_argument("--row-coefficients", type=Path, help="Use a fitted row model to encode candidate move features.")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--examples-per-epoch", type=int, default=131072)
    p.add_argument("--sampling", choices=("balanced", "uniform"), default="balanced")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.0004)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--play-every", type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    config = Qwen2Config.from_pretrained(args.base).to_dict()
    config["learned_afterstate"] = args.row_coefficients is not None
    model = DistilledPolicy(config, args.oriented)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, weights_only=True, map_location="cpu")["weights"], strict=not args.oriented)
    else:
        initialize(model, args.base, args.adapter)
    if args.row_coefficients:
        model.dynamics.coefficients.copy_(torch.load(args.row_coefficients, weights_only=True))
    model.cuda()
    train = read_data(args.train)
    dev = read_data(args.dev)
    peak = train[0].amax((1, 2))
    stages = [(peak < 7).nonzero().flatten(), ((peak >= 7) & (peak < 9)).nonzero().flatten(), (peak >= 9).nonzero().flatten()]
    student = read_data(args.student_data) if args.student_data else None
    if student:
        start = len(train[0])
        train = tuple(torch.cat((a, b)) for a, b in zip(train, student))
        stages.append(torch.arange(start, len(train[0]), device="cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.1)
    best = -1
    history = []
    files = dict(parent_adapter=args.adapter / "adapter_model.safetensors", train=args.train, dev=args.dev,
                 resume=args.resume, student=args.student_data, row_coefficients=args.row_coefficients)
    hashes = {key: file_sha256(path) for key, path in files.items() if path}
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.sampling == "uniform":
            sample = torch.randperm(len(train[0]), device="cuda")[:args.examples_per_epoch]
        else:
            sample = torch.cat([pool[torch.randint(len(pool), (args.examples_per_epoch // len(stages),), device="cuda")]
                                for pool in stages if len(pool)])
            sample = sample[torch.randperm(len(sample), device="cuda")]
        for batch_id, ids in enumerate(sample.split(args.batch)):
            b, m, _, t = [v[ids] for v in train]
            if not args.oriented and batch_id % 2:
                b, m, t = b.flip(-1), m[:, [0, 3, 2, 1]], t[:, [0, 3, 2, 1]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(b, m)
                loss = -(logits.log_softmax(1) * t).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        scheduler.step()
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = torch.cat([model(b, m).argmax(1) for b, m in zip(dev[0].split(args.batch), dev[1].split(args.batch))])
            acc = (pred == dev[2]).float().mean().item()
        stats = dict(epoch=epoch, dev_accuracy=acc)
        metric = acc
        if args.play_every:
            if epoch % args.play_every and epoch != args.epochs:
                metric = -1
            else:
                from src.benchmark_policy import evaluate
                games = evaluate(model.choose_batch, range(61000, 61032), 2000, 32)
                metric = stats["dev_mean_score"] = games["summary"]["mean_score"]
        if metric > best:
            best = metric
            best_epoch = epoch
            torch.save(dict(config=config, oriented=args.oriented, weights=model.state_dict()), args.out / "best.pt")
            if "dev_mean_score" in stats:
                (args.out / "dev_games.json").write_text(json.dumps(games, indent=2))
        history.append(stats)
        (args.out / "training.json").write_text(json.dumps(dict(args=vars(args), input_sha256=hashes,
            best_epoch=best_epoch if best >= 0 else None, parent_adapter_sha256=hashes["parent_adapter"],
            parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(), history=history),
            default=str, indent=2))
        print(stats, flush=True)


if __name__ == "__main__":
    main()
