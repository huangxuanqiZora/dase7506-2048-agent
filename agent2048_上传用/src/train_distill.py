"""Distill a search-based 2048 teacher (expectimax) into a fast neural policy.

Pipeline: collect teacher trajectories -> behavioural cloning -> DAgger rounds.
This is the on-policy view of distillation from Lectures 8 and 10: the student
generates the states, and the teacher labels every visited state.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.paths import DATA_DIR, MODELS_DIR, RESULTS_DIR
from src import game
from src.wrappers import encode_levels, encode_levels_batch
from src.baselines import ExpectimaxPolicy
from src.nets import build_net, load_policy, save_policy
from src.evaluate import evaluate, make_torch_policy
from src.symmetry import SYMMETRIES as _SYMS

from tile_rl import TileEnv


class BoardDataset(Dataset):
    """Level boards with optional random D4 symmetry augmentation."""

    def __init__(self, levels, actions, masks, augment: bool = False, seed: int = 0):
        self.levels = np.asarray(levels)
        self.actions = np.asarray(actions)
        self.masks = np.asarray(masks)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, i: int):
        levels = self.levels[i]
        action = int(self.actions[i])
        mask = self.masks[i]
        if self.augment:
            sym = int(self.rng.integers(0, len(_SYMS)))
            fn, perm = _SYMS[sym]
            levels = np.ascontiguousarray(fn(levels))
            action = perm[action]
            mask = mask[np.argsort(perm)]
        x = encode_levels(levels)
        return torch.from_numpy(x), action, torch.from_numpy(mask)


def _save_dataset(path: Path, levels, actions, masks, meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        levels=np.asarray(levels, dtype=np.uint8),
        actions=np.asarray(actions, dtype=np.int64),
        masks=np.asarray(masks, dtype=bool),
        meta=json.dumps(meta),
    )


def collect_teacher(games: int, depth: int, seed_start: int, out: Path, max_steps: int = 5000) -> dict:
    teacher = ExpectimaxPolicy(depth=depth)
    env = TileEnv(max_steps=max_steps)
    levels_all, actions_all, masks_all, meta = [], [], [], []
    t0 = time.time()
    try:
        for g in range(games):
            seed = seed_start + g
            board, info = env.reset(seed=seed)
            while True:
                levels = game.values_to_levels(board)
                action = teacher.choose_action(board, info)
                levels_all.append(levels)
                actions_all.append(action)
                masks_all.append(np.asarray(info["action_mask"], dtype=bool))
                board, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    meta.append({"seed": seed, "score": int(info["score"]), "max_tile": int(info["max_tile"])})
                    break
            if (g + 1) % 10 == 0:
                print(f"  teacher game {g + 1}/{games} | {time.time() - t0:.0f}s | {len(actions_all)} states", flush=True)
    finally:
        env.close()
    _save_dataset(out, levels_all, actions_all, masks_all, meta)
    print(f"saved {len(actions_all)} teacher states -> {out} ({time.time() - t0:.0f}s)")
    return {"states": len(actions_all), "games": games, "meta": meta}


def collect_dagger(model_path: Path, games: int, depth: int, seed_start: int, out: Path, max_steps: int = 5000) -> dict:
    net, _ = load_policy(model_path)
    student = make_torch_policy(net)
    teacher = ExpectimaxPolicy(depth=depth)
    env = TileEnv(max_steps=max_steps)
    levels_all, actions_all, masks_all, meta = [], [], [], []
    t0 = time.time()
    try:
        for g in range(games):
            seed = seed_start + g
            board, info = env.reset(seed=seed)
            while True:
                levels = game.values_to_levels(board)
                mask = np.asarray(info["action_mask"], dtype=bool)
                label = teacher.choose_action(board, info)
                levels_all.append(levels)
                actions_all.append(label)
                masks_all.append(mask)
                student_action = student(board, info)
                board, _, terminated, truncated, info = env.step(student_action)
                if terminated or truncated:
                    meta.append({"seed": seed, "score": int(info["score"]), "max_tile": int(info["max_tile"])})
                    break
            if (g + 1) % 10 == 0:
                print(f"  dagger game {g + 1}/{games} | {time.time() - t0:.0f}s | {len(actions_all)} states", flush=True)
    finally:
        env.close()
    _save_dataset(out, levels_all, actions_all, masks_all, meta)
    print(f"saved {len(actions_all)} dagger states -> {out} ({time.time() - t0:.0f}s)")
    return {"states": len(actions_all), "games": games, "meta": meta}


def _load_data(paths: list[Path]):
    levels, actions, masks = [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        levels.append(d["levels"])
        actions.append(d["actions"])
        masks.append(d["masks"])
    return (
        np.concatenate(levels, axis=0),
        np.concatenate(actions, axis=0),
        np.concatenate(masks, axis=0),
    )


def train_bc(
    data_paths: list[Path],
    tag: str,
    kind: str = "cnn",
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 256,
    val_frac: float = 0.1,
    seed: int = 0,
    device: str = "cpu",
    augment: bool = True,
    verbose: bool = True,
) -> tuple[Path, dict]:
    levels, actions, masks = _load_data(data_paths)
    n = len(actions)
    print(f"training on {n} states (from {len(data_paths)} file(s))", flush=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = BoardDataset(
        levels[train_idx], actions[train_idx], masks[train_idx], augment=augment, seed=seed
    )
    val_ds = BoardDataset(levels[val_idx], actions[val_idx], masks[val_idx], augment=False, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    net = build_net(kind).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    out_path = MODELS_DIR / f"distill_{tag}.pt"
    best_acc, best_epoch, history = -1.0, -1, []
    for epoch in range(1, epochs + 1):
        net.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb, mb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device)
            mb = mb.to(device)
            logits = net(xb).masked_fill(~mb, -1e9)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(yb)
            correct += int((logits.argmax(1) == yb).sum())
            total += len(yb)
        net.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for xb, yb, mb in val_loader:
                xb = xb.to(device).float()
                yb = yb.to(device)
                mb = mb.to(device)
                logits = net(xb).masked_fill(~mb, -1e9)
                v_correct += int((logits.argmax(1) == yb).sum())
                v_total += len(yb)
        val_acc = v_correct / max(1, v_total)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, total),
            "train_acc": correct / max(1, total),
            "val_acc": val_acc,
        }
        history.append(row)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            save_policy(net, out_path, kind, meta={"tag": tag, "epoch": epoch, "val_acc": val_acc})
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d} | loss {row['train_loss']:.4f} | train {row['train_acc']:.3f} | val {val_acc:.3f}", flush=True)
    print(f"best val acc {best_acc:.3f} @ epoch {best_epoch} -> {out_path}", flush=True)
    return out_path, {"best_val_acc": best_acc, "best_epoch": best_epoch, "history": history, "n_states": n}


def run_pipeline(args) -> dict:
    tag = args.tag
    rounds = args.rounds
    reports: list[dict] = []
    data_paths: list[Path] = []

    r0 = DATA_DIR / f"teacher_{tag}_r0.npz"
    if r0.exists():
        print(f"reusing teacher data {r0}", flush=True)
        d = np.load(r0, allow_pickle=False)
        print(f"  {len(d['actions'])} states", flush=True)
    else:
        collect_teacher(args.games, args.depth, args.seed_start, r0, args.max_steps)
    data_paths.append(r0)

    model_path, train_info = train_bc(
        data_paths, f"{tag}_r0", kind=args.arch, epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, seed=args.seed, augment=args.augment,
        verbose=not args.quiet,
    )
    eval_seeds = list(range(2026, 2026 + args.eval_episodes))
    res = evaluate(make_torch_policy(_load_net(model_path)), eval_seeds, max_steps=args.max_steps)
    reports.append({"round": 0, "model": str(model_path), "train": train_info, "eval": res["summary"]})
    print(f"[r0] eval mean={res['summary']['mean_score']:.1f} tile={res['summary']['best_max_tile']} 2048={res['summary']['reach_2048_rate']:.2f}", flush=True)

    for r in range(1, rounds):
        dpath = DATA_DIR / f"dagger_{tag}_r{r}.npz"
        if not dpath.exists():
            collect_dagger(model_path, args.dagger_games, args.depth, args.seed_start + 500 * r, dpath, args.max_steps)
        data_paths.append(dpath)
        model_path, train_info = train_bc(
            data_paths, f"{tag}_r{r}", kind=args.arch, epochs=args.epochs, lr=args.lr,
            batch_size=args.batch_size, seed=args.seed + r, augment=args.augment,
            verbose=not args.quiet,
        )
        res = evaluate(make_torch_policy(_load_net(model_path)), eval_seeds, max_steps=args.max_steps)
        reports.append({"round": r, "model": str(model_path), "train": train_info, "eval": res["summary"]})
        print(f"[r{r}] eval mean={res['summary']['mean_score']:.1f} tile={res['summary']['best_max_tile']} 2048={res['summary']['reach_2048_rate']:.2f}", flush=True)

    report_path = RESULTS_DIR / f"distill_{tag}_report.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"wrote {report_path}")
    return {"reports": reports, "report_path": str(report_path)}


def _load_net(path: Path | str):
    net, _ = load_policy(path)
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--arch", choices=["cnn", "mlp"], default="cnn")
    parser.add_argument("--games", type=int, default=60, help="teacher games for round 0")
    parser.add_argument("--dagger-games", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
