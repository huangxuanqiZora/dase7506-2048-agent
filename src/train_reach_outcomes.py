"""Learn a symmetric row-value correction from whole-game 2048 outcomes on CUDA."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.distill_teacher import afterstates, simple_scores
from src.training_io import file_sha256


PACK = np.array([1, 16, 256, 4096], np.int32)


def row_indices(levels):
    rows = levels @ PACK
    cols = levels.swapaxes(-1, -2) @ PACK
    return np.concatenate((rows, cols), axis=-1)


def collect(seeds, value, cap=2000, behavior=None):
    """Full games until the first 2048 or loss. Independent 90/10 draws for each seed."""
    n = len(seeds)
    draws = np.stack([np.random.default_rng(int(s)).random((cap+2, 2)) for s in seeds])
    board = np.zeros((n, 4, 4), np.uint8)
    active = np.arange(n)
    def spawn(move):
        flat = board.reshape(-1, 16)
        empty = flat == 0
        noise = draws[active, move]
        which = (noise[:, 0] * empty.sum(1)).astype(int)
        slot = (empty.cumsum(1) > which[:, None]).argmax(1)
        flat[np.arange(len(flat)), slot] = 1 + (noise[:, 1] < .1)
    spawn(0)
    spawn(1)
    ids, packed, stages = [], [], []
    won = np.zeros(n, dtype=bool)
    for step in range(cap):
        candidates = afterstates(board)
        valid = (candidates != board[:, None]).any((-2, -1))
        live = valid.any(1)
        if not live.any():
            break
        board, candidates, valid, active = board[live], candidates[live], valid[live], active[live]
        # Alternate known behavior policies across games to cover different failure modes.
        if behavior is None:
            scores = value[row_indices(candidates)].sum(-1)
            take_simple = active % 2 == 1
            if take_simple.any():
                scores[take_simple] = simple_scores(board[take_simple])
        else:
            scores = behavior.score_levels(board)
        chosen = np.where(valid, scores, -np.inf).argmax(1)
        board = candidates[np.arange(len(active)), chosen]
        reached = board.max((1, 2)) >= 11
        won[active[reached]] = True
        board, active = board[~reached], active[~reached]
        if not len(active):
            break
        if step % 8 == 0:
            ids.append(active.copy())
            packed.append(row_indices(board).astype(np.uint16))
            # Calibrate broad game phase separately from within-phase row patterns.
            mass = np.where(board > 0, 1 << board.astype(np.int32), 0).sum((1, 2))
            stages.append((np.minimum(mass // 128, 32) * 11 + board.max((1, 2))).astype(np.int32))
        spawn(step + 2)
    return np.concatenate(packed), np.concatenate(stages), np.concatenate(ids), won


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("experiments/reach80/value/rows.npy"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=70000)
    parser.add_argument("--games", type=int, default=1536)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--gain", type=float, default=1000)
    parser.add_argument("--behavior-depth", type=int, default=0, help="Use the learned value with lookahead for data collection.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    seed_ids = np.arange(args.seed, args.seed + args.games)
    reference = np.load(args.base)
    groups = np.array_split(seed_ids, (len(seed_ids)+255)//256)
    if args.behavior_depth:
        from src.reach_search import ReachSearch
        with ReachSearch(args.base, depth=args.behavior_depth, threads=4) as behavior:
            data = [collect(seeds, reference, behavior=behavior) for seeds in groups]
    else:
        data = [collect(seeds, reference) for seeds in groups]
    packed = np.concatenate([part[0] for part in data])
    stage = np.concatenate([part[1] for part in data])
    outcomes = np.concatenate([part[3][part[2]] for part in data])
    won = np.concatenate([part[3] for part in data])
    train_game = np.concatenate([part[2] < int(.85 * len(part[3])) for part in data])
    torch.manual_seed(702)
    torch.set_num_threads(2)
    x = torch.tensor(packed.astype(np.int32), device="cuda")
    z = torch.tensor(stage, device="cuda")
    y = torch.tensor(outcomes, dtype=torch.float32, device="cuda")
    idx = np.arange(65536)
    reverse = sum(((idx >> (4*k)) & 15) << (4*(3-k)) for k in range(4))
    canonical = torch.tensor(np.minimum(idx, reverse), device="cuda")
    x = canonical[x.long()]
    # The feature table is a trainable residual on the neural row value. Logit units
    # are calibrated within mass/peak buckets, preventing early game frequency bias.
    effect = nn.Parameter(torch.zeros(65536, device="cuda"))
    intercept = nn.Parameter(torch.zeros(33*11, device="cuda"))
    optim = torch.optim.Adam((effect, intercept), lr=.015)
    train = torch.from_numpy(np.flatnonzero(train_game)).cuda()
    for _ in range(args.steps):
        batch = train[torch.randint(len(train), (4096,), device="cuda")]
        v = effect[x[batch]]
        logits = v.sum(1) + intercept[z[batch].long()]
        loss = F.binary_cross_entropy_with_logits(logits, y[batch]) + .03 * v.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    with torch.no_grad():
        valid = torch.from_numpy(np.flatnonzero(~train_game)).cuda()
        logits = effect[x[valid]].sum(1) + intercept[z[valid].long()]
        nll = F.binary_cross_entropy_with_logits(logits, y[valid]).item()
        residual = effect[canonical].cpu().numpy()
    np.save(args.out/"residual.npy", residual)
    np.save(args.out/"rows.npy", reference + args.gain * residual)
    np.savez_compressed(args.out/"episodes.npz", seeds=seed_ids, reached_2048=won)
    trainer = dict(parent_table_sha256=file_sha256(args.base), row_sha256=file_sha256(args.out/"rows.npy"),
        residual_sha256=file_sha256(args.out/"residual.npy"), seed_range=[int(seed_ids[0]),int(seed_ids[-1])],
        train_rows=int(train_game.sum()), validation_rows=int((~train_game).sum()), game_count=len(seed_ids),
        successes=int(won.sum()), regularizer=.03, evaluation_log_loss=nll, gain=args.gain,
        game_cap=2000, behavior_depth=args.behavior_depth, optimizer_steps=args.steps, rng=702, device=torch.cuda.get_device_name(),
        objective="binary cross entropy on reaching 2048 before terminal or cap", sample_stride=8)
    (args.out/"training.json").write_text(json.dumps(trainer,indent=2))
    print(json.dumps(trainer),flush=True)


if __name__ == "__main__":
    main()
