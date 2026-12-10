"""Continue a board-policy checkpoint as a row value network for 2048."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.distill_policy import load_policy
from src.distill_teacher import line_values
from src.training_io import file_sha256


def row_inputs():
    """Unsigned 16-bit row, low nibble first, in the search engine's ordering."""
    ranks = (np.arange(65536)[:, None] >> np.arange(0, 16, 4)) & 15
    packed = np.take_along_axis(ranks, np.argsort(ranks == 0, axis=1, stable=True), axis=1)
    equal = (packed[:, 1:] > 0) & (packed[:, 1:] == packed[:, :-1])
    starts = equal & ~np.pad(equal[:, :-1], ((0, 0), (1, 0)))
    delta = np.diff(ranks ** 4, axis=1)
    mono = np.minimum(delta.clip(min=0).sum(1), (-delta).clip(min=0).sum(1))
    features = np.column_stack(((ranks == 0).sum(1), equal.sum(1) + starts.sum(1),
                                mono / 32, (ranks ** 3.5).sum(1) / 64))
    # Row scores span six orders of magnitude. The scale is independent of labels.
    scale = 1 + features.sum(1)
    unit = features / scale[:, None]
    aux = np.column_stack((1 / scale, ranks.max(1) / 16, np.log1p(scale) / 8))
    return np.column_stack((unit, aux)).astype(np.float32), (scale * 1000).astype(np.float32)


class RowValue(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.project = parent.project
        self.block = parent.block
        self.norm = parent.norm
        self.readout = parent.readout
        self.register_buffer("cos", parent.rotary_cos[:, :1].clone())

    def encode(self, features):
        embedded = self.project(features).unsqueeze(1)
        cos = self.cos.to(embedded.dtype)
        hidden = self.block(embedded, position_embeddings=(cos, torch.zeros_like(cos)))
        return self.norm(hidden[:, 0])

    def forward(self, features):
        return self.readout(self.encode(features)).flatten()


@torch.no_grad()
def calibrate(model, x, y):
    """Fit the scalar readout to the learned features in full precision."""
    chunks = [model.encode(batch).double() for batch in x.split(1024)]
    hidden = torch.cat(chunks)
    design = torch.column_stack((hidden, torch.ones_like(hidden[:, 0])))
    gram = design.T @ design
    gram.diagonal().add_(1e-6)
    coeff = torch.linalg.solve(gram, design.T @ y.double())
    model.readout.weight.copy_(coeff[:-1][None].float())
    model.readout.bias.copy_(coeff[-1:].float())


@torch.no_grad()
def export_rows(model, x, scale):
    pred = torch.cat([model(batch) for batch in x.split(1024)]) * scale
    idx = np.arange(65536)
    rev = sum(((idx >> (4*k)) & 15) << (4*(3-k)) for k in range(4))
    return (pred + pred[torch.as_tensor(rev, device=x.device)]) * .5


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, default=Path("experiments/distill_afterstate/best.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=384)
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--controls-only", action="store_true", help="Export the untrained row interface and exact teacher.")
    p.add_argument("--restore", type=Path, help="Export a previously trained row network without training.")
    p.add_argument("--residual", type=Path, help="Add a learned 2048 outcome residual to the restored table.")
    p.add_argument("--gain", type=float, default=1000)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    parent = load_policy(args.parent, device="cpu")
    model = RowValue(parent).cuda().train()
    initial = model.block.mlp.down_proj.weight.detach().clone()
    features, scale = row_inputs()
    x, scale = (torch.as_tensor(a, device="cuda") for a in (features, scale))
    target = torch.tensor(line_values(), device="cuda")
    y = target / scale
    if args.residual and not args.restore:
        p.error("--residual requires --restore")
    if args.restore:
        weights = torch.load(args.restore, weights_only=True, map_location="cpu")
        if file_sha256(args.parent) != weights["parent_sha256"]:
            raise ValueError("Checkpoint parent hash mismatch.")
        model.load_state_dict(weights["weights"])
        rows = export_rows(model.eval(), x, scale).cpu().numpy()
        if args.residual:
            residual = np.load(args.residual, allow_pickle=False)
            if residual.shape != rows.shape or not np.isfinite(residual).all():
                raise ValueError("Expected a finite residual for every row.")
            rows += args.gain * residual
        np.save(args.out / "rows.npy", rows)
        print(file_sha256(args.out / "rows.npy"))
        return
    if args.controls_only:
        np.save(args.out / "parent_rows.npy", export_rows(model.eval(), x, scale).cpu().numpy())
        np.save(args.out / "teacher_rows.npy", line_values())
        (args.out / "controls.json").write_text(json.dumps(dict(parent_sha256=file_sha256(args.parent),
            parent_rows_sha256=file_sha256(args.out / "parent_rows.npy"),
            teacher_rows_sha256=file_sha256(args.out / "teacher_rows.npy")), indent=2))
        return
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.steps, eta_min=2e-5)
    for step in range(args.steps):
        # Include common low ranks along with uniform coverage of the full table.
        ids = torch.cat((torch.randint(65536, (384,), device="cuda"),
                         (torch.randint(9, (128, 4), device="cuda") << torch.arange(0,16,4,device="cuda")).sum(1)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x[ids]).float()
            loss = (pred - y[ids]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optim.step()
        scheduler.step()
    model.eval()
    calibrate(model, x, y)
    with torch.no_grad():
        pred = export_rows(model, x, scale)
        error = (pred - target).abs()
        relative_change = float((model.block.mlp.down_proj.weight - initial).norm() / initial.norm())
    table = args.out / "rows.npy"
    weights = args.out / "value.pt"
    np.save(table, pred.cpu().numpy())
    torch.save(dict(weights=model.state_dict(), parent_sha256=file_sha256(args.parent)), weights)
    metadata = dict(parent=str(args.parent), parent_sha256=file_sha256(args.parent), device=torch.cuda.get_device_name(),
                    optimization="CUDA BF16 AdamW, FP64 ridge calibration, FP32 export", seed=args.seed,
                    rows=len(target), proxy_target="src.distill_teacher.line_values", optimizer_steps=args.steps,
                    row_training_game_seeds=[], parameters=sum(p.numel() for p in model.parameters()),
                    relative_down_projection_change=relative_change, mean_absolute_error=float(error.mean()),
                    median_absolute_error=float(error.median()), max_absolute_error=float(error.max()),
                    table_sha256=file_sha256(table), checkpoint_sha256=file_sha256(weights))
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
