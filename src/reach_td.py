"""Train a symmetric n-tuple residual over the continued Qwen values by GPU self-play."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from src.benchmark_policy import evaluate
from src.training_io import file_sha256


PATTERNS = ((0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10),
            (0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9))
DEV_SEEDS = range(76000, 76064)


def warm_table(dataset, base, scale, destination, steps):
    """Fit search preferences to one-move, D4-shared n-tuple values before self-play."""
    import torch
    from src.distill_teacher import afterstates
    from src.train_reach_outcomes import row_indices
    with np.load(dataset, allow_pickle=False) as source:
        boards = source["levels"]
        soft = source["targets"].astype(np.float32)
        mask = source["masks"].astype(bool)
        actions = source["actions"]
        seeds = np.unique(source["episode_seeds"])
    layout = np.arange(16).reshape(4, 4)
    mappings = [np.rot90(s,k).flatten() for s in (layout,layout[:, ::-1]) for k in range(4)]
    slots = np.stack([np.stack([mapping[list(pattern)] for mapping in mappings])
                      for pattern in PATTERNS]).reshape(-1, 6)
    radix = 12**np.arange(6)
    offsets = np.repeat(np.arange(len(PATTERNS))*12**6,8)
    ids_chunks, bias_chunks = [], []
    parent_rows = np.load(base)
    def mass(x):
        return (np.exp2(x.astype(float)) * x).sum((-2, -1))
    for start in range(0,len(boards),512):
        pre = boards[start:start+512]
        after = afterstates(pre)
        idx = after.reshape(-1,4,16)[...,slots].clip(max=11) @ radix + offsets
        ids_chunks.append(idx.astype(np.int32))
        bias_chunks.append(mass(after)-mass(pre)[:,None]+scale*parent_rows[row_indices(after)].sum(-1))
    ids = torch.tensor(np.concatenate(ids_chunks),device="cuda")
    fixed = torch.tensor(np.concatenate(bias_chunks),dtype=torch.float32,device="cuda")
    valid = torch.from_numpy(mask).cuda()
    target = torch.from_numpy(soft).cuda()
    weight = torch.nn.Parameter(torch.zeros(len(PATTERNS)*12**6,device="cuda"))
    opt = torch.optim.AdamW([weight], lr=.15, weight_decay=1e-6, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.025)
    torch.manual_seed(713)
    for _ in range(steps):
        take = torch.randint(len(boards),(512,),device="cuda")
        scores = weight[ids[take]].sum(-1)+fixed[take]
        logprob = (scores/4).masked_fill(~valid[take],-1e8).log_softmax(1)
        loss = -(target[take]*logprob).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    with torch.no_grad():
        pred = torch.cat([(weight[i].sum(-1)+b).masked_fill(~m,-1e8).argmax(1)
                          for i,b,m in zip(ids.split(512),fixed.split(512),valid.split(512))])
    weights = destination/"warm.npy"
    np.save(weights,weight.detach().view(len(PATTERNS),-1).cpu().numpy())
    report = dict(source=str(dataset),source_sha256=file_sha256(dataset),base_sha256=file_sha256(base),
                  seed_range=[int(seeds.min()),int(seeds.max())],rows=len(boards), updates=steps,
                  train_accuracy=float(np.mean(pred.cpu().numpy()==actions)),weight_sha256=file_sha256(weights))
    (destination/"warmup.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("experiments/reach80/value/rows.npy"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--warm-table", type=Path)
    p.add_argument("--fit-demos", type=Path, help="Only fit the n-tuple residual to new demonstration games.")
    p.add_argument("--demo-updates", type=int, default=1800)
    p.add_argument("--start-seed", type=int, default=120192)
    p.add_argument("--games", type=int, default=32768)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--check-every", type=int, default=8192)
    p.add_argument("--dev-games", type=int, default=len(DEV_SEEDS))
    p.add_argument("--dev-max-steps", type=int, default=2000)
    p.add_argument("--base-scale", type=float, default=.003)
    p.add_argument("--optimistic", type=float, default=16000.)
    p.add_argument("--goal-bonus", type=float, default=20000.)
    p.add_argument("--alpha", type=float, default=.05)
    p.add_argument("--epsilon", type=float, default=.001)
    p.add_argument("--tc", action="store_true")
    args = p.parse_args()
    if min(args.games, args.chunk, args.check_every, args.dev_max_steps) < 1 or args.start_seed < 120000:
        p.error("Use a positive number of games and the assigned training split.")
    if not 1 <= args.dev_games <= len(DEV_SEEDS):
        p.error(f"--dev-games must be in [1, {len(DEV_SEEDS)}]")
    development = DEV_SEEDS[:args.dev_games]
    args.out.mkdir(parents=True, exist_ok=False)
    if args.fit_demos:
        warm_table(args.fit_demos,args.base,args.base_scale,args.out,args.demo_updates)
        return
    from src.reach_td_kernel import TupleGPU
    model = (TupleGPU.load(args.resume) if args.resume else
             TupleGPU(PATTERNS, radix=12, base_rows=np.load(args.base), base_scale=args.base_scale,
                      optimistic=args.optimistic, goal_bonus=args.goal_bonus, temporal_coherence=args.tc))
    if args.resume and not np.array_equal(model.base.cpu().numpy(), np.load(args.base, allow_pickle=False)):
        p.error("The resumed TD checkpoint was trained with a different --base row table.")
    if args.warm_table:
        if args.resume:
            p.error("Use either --resume or --warm-table.")
        model.weights.add_(torch.tensor(np.load(args.warm_table), device="cuda"))
    meta = dict(args=vars(args), initial_table_sha256=file_sha256(args.base), device=torch.cuda.get_device_name(),
                resume_sha256=file_sha256(args.resume) if args.resume else None,
                training_seed_range=[args.start_seed, args.start_seed + args.games - 1],
                development_seeds=[development.start, development.stop-1], history=[])
    best = (-1., -1.)
    started = time.perf_counter()
    outcomes = []
    for start in range(0, args.games, args.chunk):
        n = min(args.chunk, args.games-start)
        seeds = np.arange(args.start_seed+start, args.start_seed+start+n, dtype=np.uint64)
        stats = model.train(seeds, cap=2000, alpha=args.alpha, eps=args.epsilon)
        outcomes.append(stats)
        done = start + n
        if done // args.check_every == start // args.check_every and done != args.games:
            continue
        t = time.perf_counter()
        games = evaluate(model.choose_batch, development, args.dev_max_steps, 64)
        summary = games["summary"]
        key = (summary["reach_2048_rate"], summary["mean_score"])
        row = dict(games=done, selfplay_last_chunk_rate=float((stats[:, 1]>=2048).mean()),
                   development=summary, elapsed_seconds=t-started, eval_seconds=time.perf_counter()-t)
        if key > best:
            best = key
            staged = args.out / "next-best.pt"
            model.save(staged)
            os.replace(staged, args.out / "best.pt")
            (args.out / "dev.json").write_text(json.dumps(games, indent=2))
            meta["best_games"] = done
        meta["history"].append(row)
        (args.out / "training.json").write_text(json.dumps(meta, default=str, indent=2))
        print(json.dumps(row), flush=True)
    model.save(args.out / "last.pt")
    stats = np.concatenate(outcomes)
    np.savez_compressed(args.out / "selfplay.npz",
                        seeds=np.arange(args.start_seed, args.start_seed+args.games),
                        score=stats[:,0], max_tile=stats[:,1], steps=stats[:,2])


if __name__ == "__main__":
    main()
