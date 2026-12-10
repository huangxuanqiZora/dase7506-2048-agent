"""Fine-tune the original Qwen block to rank moves using learned one-move TD features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.benchmark_policy import evaluate
from src.distill_policy import load_policy
from src.export_policy import BoardMoves
from src.reach_td_kernel import symmetry_patterns
from src.training_io import file_sha256


class TupleQwen(nn.Module):
    def __init__(self, parent, td):
        super().__init__()
        self.dynamics = parent.dynamics
        self.project = parent.project
        self.block = parent.block
        self.norm = parent.norm
        self.readout = parent.readout
        self.register_buffer("cos", parent.rotary_cos.clone())
        cfg, data = td["config"], td["tensors"]
        if self.project.in_features != len(cfg["patterns"]) + 3:
            raise ValueError("The parent input width must fit the tuple groups, merge, row value and goal bonus.")
        self.radix = cfg["radix"]
        self.base_scale = cfg["base_scale"]
        self.goal_bonus = cfg["goal_bonus"]
        self.register_buffer("cells", torch.from_numpy(symmetry_patterns(cfg["patterns"])))
        self.register_buffer("powers", self.radix ** torch.arange(self.cells.size(-1)))
        self.register_buffer("offsets", torch.arange(len(self.cells))[:, None] * data["weights"].size(1))
        self.register_buffer("table", data["weights"].flatten())
        self.register_buffer("row_table", data["base"])
        self.register_buffer("places", 16 ** torch.arange(4))

    def raw_inputs(self, levels):
        after = self.dynamics.afterstates(levels).long()
        line = self.row_table[(after * self.places).sum(-1)].sum(-1)
        columns = self.row_table[(after.transpose(-2, -1) * self.places).sum(-1)].sum(-1)
        line = (line + columns) * self.base_scale
        gain = (after * (1 << after)).sum((-2,-1)) - (levels * (1 << levels)).sum((-2,-1))[:, None]
        goal = ((levels.amax((-2,-1)) < 11)[:, None] & (after.amax((-2,-1)) >= 11)) * self.goal_bonus
        ranks = after.flatten(-2).clamp_max(self.radix-1)[..., self.cells]
        index = (ranks * self.powers).sum(-1) + self.offsets
        groups = self.table[index].sum(-1)
        return torch.cat((gain.unsqueeze(-1), line.unsqueeze(-1), groups, goal.unsqueeze(-1)), dim=-1)

    @staticmethod
    def normalize_inputs(parts, legal):
        # One scale per board preserves the TD ranking across all seven terms.
        mask = legal.unsqueeze(-1)
        centered = parts - (parts * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        centered = centered * mask
        return centered / centered.abs().amax((1,2), keepdim=True).clamp_min(1.)

    def inputs(self, levels, legal):
        return self.normalize_inputs(self.raw_inputs(levels), legal)

    def hidden(self, features):
        h = self.project(features)
        c = self.cos.to(h.dtype)
        return self.norm(self.block(h, position_embeddings=(c, torch.zeros_like(c))))

    def forward(self, levels, legal):
        h = self.hidden(self.inputs(levels, legal))
        return self.readout(h).squeeze(-1).masked_fill(~legal, -1e9)


def fit_head(model, x, m, targets=None):
    if targets is None:
        targets = x.sum(-1)
    width = model.readout.in_features + 1
    gram = x.new_zeros(width, width, dtype=torch.float64)
    rhs = x.new_zeros(width, dtype=torch.float64)
    with torch.no_grad():
        for f, legal, target in zip(x.split(512), m.split(512), targets.split(512)):
            h = model.hidden(f)[legal].double()
            h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
            gram += h.T @ h
            rhs += h.T @ target[legal].double()
        gram.diagonal().add_(1e-5)
        coef = torch.linalg.solve(gram, rhs)
        model.readout.weight.copy_(coef[:-1][None].float())
        model.readout.bias.copy_(coef[-1:].float())


def train_ranker(model, x, legal_masks, targets, updates):
    """Optimize and calibrate on explicit teacher targets, also for feature ablations."""
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, fused=True)
    model.train()
    for _ in range(updates):
        idx = torch.randint(len(x), (256,), device=x.device)
        features, legal = x[idx], legal_masks[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.readout(model.hidden(features)).squeeze(-1).float()
            loss = (pred - targets[idx])[legal].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
    model.eval()
    fit_head(model, x, legal_masks, targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--td", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("experiments/distill_afterstate/best.pt"))
    parser.add_argument("--resume-qwen", type=Path, help="Continue from a saved qwen.pt with the same TD weights.")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--updates", type=int, default=192)
    parser.add_argument("--boards-per-file", type=int, default=48000)
    parser.add_argument("--dev-games", type=int, default=64)
    parser.add_argument("--dev-max-steps", type=int, default=2000)
    args = parser.parse_args()
    if min(args.updates, args.boards_per_file, args.dev_max_steps) < 1 or not 1 <= args.dev_games <= 64:
        parser.error("Use positive training and evaluation budgets with 1 to 64 development games.")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(715)
    rng = np.random.default_rng(715)
    model = TupleQwen(load_policy(args.parent, "cpu"), torch.load(args.td, map_location="cpu", weights_only=True)).cuda()
    if args.resume_qwen:
        saved = torch.load(args.resume_qwen, map_location="cpu", weights_only=True)
        if (saved["parent_sha256"], saved["td_sha256"]) != (file_sha256(args.parent), file_sha256(args.td)):
            raise ValueError("Qwen continuation requires the original parent and matching TD features.")
        parameters = dict(model.named_parameters())
        if parameters.keys() != saved["weights"].keys():
            raise ValueError("Qwen checkpoint has a different set of trainable parameters.")
        with torch.no_grad():
            for name, param in parameters.items():
                param.copy_(saved["weights"][name])
    x, masks = [], []
    with torch.no_grad():
        for p in args.data:
            with np.load(p,allow_pickle=False) as d:
                all_levels = d["levels"]
                idx = rng.choice(len(all_levels), min(args.boards_per_file, len(all_levels)), replace=False)
                levels = torch.as_tensor(all_levels[idx], device="cuda").long()
                legal = torch.as_tensor(d["masks"][idx], device="cuda").bool()
            masks.append(legal)
            x.extend(model.inputs(board, mask) for board, mask in zip(levels.split(512), legal.split(512)))
    x, m = torch.cat(x), torch.cat(masks)
    train_ranker(model, x, m, x.sum(-1), args.updates)
    state = args.out / "qwen.pt"
    torch.save(dict(parent_sha256=file_sha256(args.parent), td_sha256=file_sha256(args.td),
                    weights={k:v.cpu() for k,v in model.named_parameters()}), state)
    boards = torch.randint(1, 11, (5,4,4))
    legal = torch.ones((5,4), dtype=torch.bool)
    legal[0] = False
    deploy = BoardMoves(model.cpu()).eval()
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(deploy,(2**boards,legal),check_trace=False))
        for n in (1,3,5):
            torch.testing.assert_close(traced(2**boards[:n],legal[:n]), deploy(2**boards[:n],legal[:n]))
    path=args.out/"policy.pt"
    info=dict(source_sha256=file_sha256(state),parent_sha256=file_sha256(args.parent),td_sha256=file_sha256(args.td),
              actions=["UP","RIGHT","DOWN","LEFT"],terminal_action=-1,lookahead_player_moves=1)
    with path.open("xb") as f:
        torch.jit.save(traced, f, _extra_files={"policy.json":json.dumps(info)})
    from src.benchmark_policy import deployed_policy
    choose,_ = deployed_policy(path,"cuda")
    dev = evaluate(choose, range(76000, 76000 + args.dev_games), args.dev_max_steps, 32)
    (args.out/"dev.json").write_text(json.dumps(dev,indent=2))
    meta=dict(args=vars(args),input_sha256={str(p):file_sha256(p) for p in args.data},
              td_sha256=file_sha256(args.td),parent_sha256=file_sha256(args.parent),policy_sha256=file_sha256(path),
              cuda_device=torch.cuda.get_device_name(),development=dev["summary"])
    (args.out/"training.json").write_text(json.dumps(meta,default=str,indent=2))
    print(json.dumps(dev["summary"]),flush=True)


if __name__=="__main__":
    main()
