"""Offline expectimax labels from a symmetric or fixed-corner row heuristic.

Row evaluation follows https://github.com/nneonneo/2048-ai/blob/master/2048.cpp
Copyright (c) 2014-2019 Robert Xiao <nneonneo@gmail.com> and contributors.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


def metadata(cache):
    inputs = {}
    for file in sorted(cache.glob("*.npz")):
        with file.open("rb") as stream:
            inputs[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(input_caches_sha256=inputs, numpy=np.__version__, cap=2000, temperature=300,
                source="https://github.com/nneonneo/2048-ai/blob/master/2048.cpp",
                teacher="max direction -> expected spawn -> max direction -> row/column value",
                parameters=dict(empty=270, merge=700, monotonicity=47, monotonicity_power=4,
                                rank_sum=11, rank_power=3.5, loss_value=-1e7))


@lru_cache(maxsize=1)
def left_table():
    """Map packed four-cell rows to the result of a single left slide."""
    shifts = np.arange(0, 16, 4)
    rows = ((np.arange(65536)[:, None] >> shifts) & 15).astype(np.uint8)
    def compact(values):
        return np.take_along_axis(values, np.argsort(values == 0, axis=1, stable=True), axis=1)
    rows = compact(rows)
    for col in range(3):
        match = (rows[:, col] != 0) & (rows[:, col] == rows[:, col + 1])
        rows[match, col] += 1
        rows[match, col + 1] = 0
    return compact(rows)


def afterstates(boards):
    """Return N × 4 × 4 × 4 afterstates in UP, RIGHT, DOWN, LEFT order."""
    # At a 2000-move cap, even all-4 spawns carry less than 8192 total mass.
    if np.any(boards > 14):
        raise ValueError("teacher input exceeds the 2000-move experiment range")
    def left(rows):
        index = rows.astype(np.int32) @ np.array([1, 16, 256, 4096], np.int32)
        return left_table()[index]
    cols = boards.swapaxes(-2, -1)
    return np.stack([left(cols).swapaxes(-2, -1), left(boards[:, :, ::-1])[:, :, ::-1],
                     left(cols[:, :, ::-1])[:, :, ::-1].swapaxes(-2, -1), left(boards)], axis=1)


@lru_cache(maxsize=1)
def line_values():
    """Monotonicity, vacant squares, potential merges and tile ranks (nneonneo/2048-ai)."""
    lines = (np.arange(65536)[:, None] >> np.arange(0, 16, 4)) & 15
    diff = np.diff(lines**4, axis=1)
    monotonicity = np.minimum(np.maximum(diff,0).sum(1), np.maximum(-diff,0).sum(1))
    packed = np.take_along_axis(lines, np.argsort(lines == 0,axis=1,stable=True),axis=1)
    same = (packed[:,1:] > 0) & (packed[:,1:] == packed[:,:-1])
    starts = same & ~np.pad(same[:,:-1], ((0,0),(1,0)))
    return (270*(lines == 0).sum(1) + 700*(same.sum(1)+starts.sum(1))
            -47*monotonicity -11*(lines**3.5).sum(1)).astype(np.float32)


@lru_cache(maxsize=1)
def directional_penalties():
    lines = (np.arange(65536)[:, None] >> np.arange(0, 16, 4)) & 15
    slopes = np.diff(lines ** 4, axis=1)
    up = np.maximum(slopes, 0).sum(1)
    down = np.maximum(-slopes, 0).sum(1)
    least = np.minimum(up, down)
    return (up - least).astype(np.float32), (down - least).astype(np.float32)


def position_value(boards, fixed_corner=False):
    weights = np.array([1,16,256,4096], np.int32)
    rows = boards @ weights
    columns = boards.swapaxes(-2,-1) @ weights
    lut = line_values()
    value = lut[rows].sum(-1) + lut[columns].sum(-1)
    if fixed_corner:
        forward, reverse = directional_penalties()
        value -= 23.5 * (forward[columns].sum(-1) + forward[rows[...,::2]].sum(-1)
                         + reverse[rows[...,1::2]].sum(-1))
    return value


def evaluate_actions(boards, fixed_corner=False):
    after = afterstates(boards)
    mask = (after != boards[:, None]).any(axis=(2, 3))
    scores = np.full(mask.shape, -np.inf, np.float32)
    valid = after[mask].reshape(-1,16)
    if len(valid) == 0:
        return scores, after
    board_ids, gaps = np.where(valid == 0)
    totals = np.zeros(len(valid))
    for spawn, probability in ((1,0.9),(2,0.1)):
        children = valid[board_ids].copy()
        children[np.arange(len(gaps)), gaps] = spawn
        children = children.reshape(-1,4,4)
        options = afterstates(children)
        legal = (options != children[:,None]).any(axis=(-1,-2))
        best = np.where(legal, position_value(options, fixed_corner), -1e7).max(axis=1)
        totals += probability * np.bincount(board_ids, weights=best, minlength=len(valid))
    scores[mask] = totals / (valid == 0).sum(axis=1)
    return scores, after


def label(boards, scores=None, fixed_corner=False, temperature=300.):
    if scores is None:
        scores = np.concatenate([evaluate_actions(boards[i:i+256], fixed_corner)[0]
                                 for i in range(0,len(boards),256)])
    masks = np.isfinite(scores)
    if not masks.any(axis=1).all():
        raise ValueError("terminal boards cannot be policy targets")
    best = scores.max(axis=1, keepdims=True)
    targets = np.exp(np.clip((scores - best)/temperature, -80, 0)) * masks
    targets /= targets.sum(axis=1, keepdims=True)
    return dict(levels=boards, masks=masks, scores=scores, targets=targets, actions=scores.argmax(axis=1))


def simple_scores(boards):
    """Integer teacher scores using actual merge rewards and rank-based edge/corner features."""
    pre = boards.astype(np.int32)
    after = afterstates(boards).astype(np.int32)
    def merge_mass(x):
        return np.sum(np.left_shift(1, x) * x, axis=(-1, -2))
    gain = merge_mass(after) - merge_mass(pre)[:, None]
    horizontal = np.diff(after, axis=-1)
    vertical = np.diff(after, axis=-2)
    smooth = np.abs(horizontal).sum((-1, -2)) + np.abs(vertical).sum((-1, -2))
    equal = ((horizontal == 0) * after[..., :, :-1]).sum((-1, -2))
    equal += ((vertical == 0) * after[..., :-1, :]).sum((-1, -2))
    peak = after.max((-1, -2))
    corner = peak * (after[..., ::3, ::3] == peak[..., None, None]).any((-1, -2))
    legal = (after != pre[:, None]).any((-1, -2))
    return np.where(legal, 1000 * gain - 4 * smooth + 5 * equal + 20 * corner, -np.inf).astype(np.float32)


def relabel_simple(source, destination):
    """Use equal-size random samples of early, middle, and late training boards when available."""
    destination.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    info = dict(formula="1000 * immediate_merge - 4 * S + 5 * E + 20 * C",
                S="sum of absolute adjacent rank differences including empty cells",
                E="sum of ranks of equal adjacent pairs along rows and columns",
                C="max board rank if any maximum is in any corner, else zero",
                source="Project one-step teacher ablation in experiments/distill_benchmark/simple_integer_teacher.json",
                temperature=4.0, sample_seed=7, tie_order=["UP", "RIGHT", "DOWN", "LEFT"])
    for split in ("dev", "train"):
        path = source / f"{split}.npz"
        with np.load(path, allow_pickle=False) as data:
            levels, masks, seeds = [data[k] for k in ("levels", "masks", "episode_seeds")]
        if split == "train" and len(levels) > 100_000:
            groups = np.digitize(levels.max((1, 2)), [7, 9])
            weights = np.minimum(np.bincount(groups, minlength=3), [33334, 33333, 33333])
            ids = np.concatenate([rng.choice(np.flatnonzero(groups == i), n, replace=False)
                                  for i, n in enumerate(weights)])
            if len(ids) < 100_000:
                extras = np.setdiff1d(np.arange(len(levels)), ids)
                ids = np.concatenate([ids, rng.choice(extras, 100_000 - len(ids), replace=False)])
            rng.shuffle(ids)
            levels, masks, seeds = levels[ids], masks[ids], seeds[ids]
        scores = np.concatenate([simple_scores(levels[i:i+4096]) for i in range(0, len(levels), 4096)])
        payload = label(levels, scores=scores, temperature=4.)
        if not np.array_equal(masks, payload["masks"]):
            raise ValueError(f"source and generated masks differ in {path}")
        with (destination / path.name).open("xb") as stream:
            np.savez_compressed(stream, **payload, episode_seeds=seeds)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        counts = np.bincount(np.digitize(levels.max((1, 2)), [7, 9]), minlength=3).tolist()
        info[split] = dict(source_path=str(path), source_sha256=digest,
                           rows=len(levels), rows_by_stage_0_to_6_7_to_8_9_plus=counts)
    (destination / "meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def trajectories(seeds, cap=2000, choose=None, fixed_corner=False):
    """One independent NumPy generator per episode with uniform empty-cell and 90/10 spawns."""
    rngs = [np.random.default_rng(seed) for seed in seeds]
    ids = np.arange(len(seeds))
    boards = np.zeros((len(seeds),4,4), np.uint8)
    def spawn(positions, active):
        for b, idx in zip(positions, active, strict=True):
            rng = rngs[idx]
            flat = b.reshape(-1)
            slot = rng.choice(np.flatnonzero(flat == 0))
            flat[slot] = 1 if rng.random() > 0.1 else 2
    spawn(boards, ids)
    spawn(boards, ids)
    # The change in sum(tile * log2(tile)) equals the sum of all merges.
    def mass(x):
        return (np.exp2(x.astype(float)) * x).sum(axis=(1,2)).astype(np.int64)
    records, evaluations, sources = [], [], []
    returns = np.zeros(len(seeds), dtype=np.int64)
    for _ in range(cap):
        scores, after = evaluate_actions(boards, fixed_corner)
        live = np.isfinite(scores).any(axis=1)
        if not live.any():
            break
        ids = ids[live]
        pre = boards[live]
        active_scores = scores[live]
        actions = active_scores.argmax(axis=1) if choose is None else choose(pre, np.isfinite(active_scores))
        boards = after[live, actions]
        records.append(pre)
        evaluations.append(scores[live])
        sources.append(np.asarray(seeds)[ids])
        returns[ids] += mass(boards) - mass(pre)
        spawn(boards, ids)
    return label(np.concatenate(records), np.concatenate(evaluations)), np.concatenate(sources), returns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-seed", type=int, default=51000)
    ap.add_argument("--dev-seed", type=int, default=52000)
    ap.add_argument("--games", type=int, default=320)
    ap.add_argument("--dev-games", type=int, default=12)
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--fixed-corner", action="store_true", help="Use a fixed top-left snake orientation")
    ap.add_argument("--student-states", type=Path, help="Additionally relabel training-only student boards")
    ap.add_argument("--collect-student", type=Path, help="Collect student-labeled-by-teacher trajectories to --out FILE.npz")
    ap.add_argument("--simple-from-dir", type=Path, help="Relabel existing train/dev NPZ with the one-ply integer teacher")
    args = ap.parse_args()
    if args.simple_from_dir:
        relabel_simple(args.simple_from_dir, args.out)
        return
    if args.collect_student:
        import torch
        from src.distill_policy import load_policy

        if args.out.exists() or args.out.with_suffix(".json").exists():
            ap.error("choose a fresh student dataset path")
        torch.set_num_threads(6)
        student = load_policy(args.collect_student, "cpu")
        @torch.inference_mode()
        def choose(levels, masks):
            return student(torch.from_numpy(levels).long(), torch.from_numpy(masks)).argmax(1).numpy()
        seeds = range(args.train_seed, args.train_seed + args.games)
        data, ids, scores = trajectories(seeds, choose=choose, fixed_corner=args.fixed_corner)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            np.savez_compressed(stream, **data, episode_seeds=ids)
        with args.collect_student.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        args.out.with_suffix(".json").write_text(json.dumps(dict(checkpoint_sha256=sha,
            device="cpu", seeds=[seeds[0], seeds[-1]], mean=float(scores.mean()), rows=len(ids)), indent=2))
        return
    train_seeds = list(range(args.train_seed, args.train_seed + args.games))
    dev_seeds = list(range(args.dev_seed, args.dev_seed + args.dev_games))
    if not train_seeds or not dev_seeds or min(args.train_seed, args.dev_seed) < 0:
        ap.error("game counts must be positive and starting seeds nonnegative")
    if set(train_seeds) & set(dev_seeds):
        ap.error("training and validation trajectories must be disjoint")
    caches = sorted(args.cache.glob("*.npz"))
    if not caches:
        ap.error(f"no cached trajectories under {args.cache}")
    for cache in caches:
        with np.load(cache, allow_pickle=False) as data:
            cached_seeds = {row["seed"] for row in json.loads(data["meta"].item())}
        if cached_seeds.intersection(dev_seeds):
            ap.error(f"validation seeds overlap {cache}")
    if args.student_states:
        with np.load(args.student_states) as data:
            if set(data["episode_seeds"]).intersection(dev_seeds):
                ap.error("student seeds overlap validation")
        caches.append(args.student_states)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = metadata(args.cache)
    if args.fixed_corner:
        meta["parameters"]["fixed_top_left_penalty"] = 23.5
    if args.student_states:
        with args.student_states.open("rb") as input_file:
            meta["student_source_sha256"] = hashlib.file_digest(input_file, "sha256").hexdigest()
    for split,seeds in [("dev",dev_seeds),("train",train_seeds)]:
        payload, ids, ret = trajectories(seeds, fixed_corner=args.fixed_corner)
        if split == "train":
            for cache in caches:
                with np.load(cache, allow_pickle=False) as d:
                    more = d["levels"]
                    source_ids = d["episode_seeds"] if cache == args.student_states else np.full(len(more),-1,dtype=int)
                additional = label(more, fixed_corner=args.fixed_corner)
                payload = {key: np.concatenate([value, additional[key]]) for key, value in payload.items()}
                ids = np.concatenate([ids,source_ids])
        path = args.out / f"{split}.npz"
        np.savez_compressed(path, **payload, episode_seeds=ids)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream,"sha256").hexdigest()
        meta[split] = dict(sha256=sha, rows=len(ids), seeds=seeds, scores=ret.tolist(),
                           mean_teacher_score=float(np.mean(ret)), cached_rows=int((ids<0).sum()))
        print(split,len(ids),meta[split]["mean_teacher_score"],flush=True)
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
