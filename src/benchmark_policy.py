"""Play paired seed-matched games using the real environment and batched policies."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from src import game
from baseline import summarize
from tile_rl import TileEnv


def evaluate(choose_batch, seeds, max_steps=2000, batch_size=32, allow_fallback=False):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or batch_size < 1:
        raise ValueError("Provide distinct episode seeds and a positive batch size")
    remaining = iter(map(int, seeds))
    episodes = []
    with ExitStack() as stack:
        active = {}

        def reset(env, seed):
            board, info = env.reset(seed=seed)
            active[env] = (seed, board, info, np.random.default_rng(seed), 0)

        for _ in range(min(batch_size, len(seeds))):
            reset(stack.enter_context(TileEnv(max_steps=max_steps)), next(remaining))
        while active:
            boards = np.stack([row[1] for row in active.values()])
            masks = np.stack([row[2]["action_mask"] for row in active.values()]).astype(bool)
            actions = choose_batch(boards, masks)
            for (env, (seed, _, _, rng, invalid)), mask, a in zip(list(active.items()), masks, actions, strict=True):
                if not isinstance(a, (int, np.integer)) or not 0 <= a < 4 or not mask[a]:
                    if not allow_fallback:
                        raise ValueError(f"Policy returned illegal action {a} at seed {seed}")
                    invalid += 1
                    a = int(rng.choice(np.flatnonzero(mask)))
                board, _, terminated, truncated, info = env.step(int(a))
                if terminated or truncated:
                    episodes.append(dict(seed=seed, score=info["score"], max_tile=info["max_tile"],
                        reached_2048=info["reached_2048"], steps=info["steps"], no_op_count=info["no_op_count"],
                        terminated=terminated, truncated=truncated, fallback_moves=invalid))
                    next_seed = next(remaining, None)
                    if next_seed is None:
                        del active[env]
                    else:
                        reset(env, next_seed)
                else:
                    active[env] = seed, board, info, rng, invalid
    episodes.sort(key=lambda e: e["seed"])
    return dict(max_steps=max_steps, summary=summarize(episodes), episodes=episodes)


def oracle_actions(boards, masks):
    actions = []
    for board, mask in zip(boards, masks, strict=True):
        levels = game.values_to_levels(board)
        before = game.evaluate(levels)
        actions.append(max(np.flatnonzero(mask), key=lambda a: game.move_reward(levels, int(a), phi_before=before)))
    return actions


def deployed_policy(path, device):
    import torch
    extras = {"policy.json": ""}
    model = torch.jit.load(str(path), map_location=device, _extra_files=extras).eval()
    # Frozen TorchScript moves weights into graph constants. Read their actual dtypes.
    weights = [n.t("value") for n in model.inlined_graph.nodes()
               if n.kind() == "prim::Constant" and n.hasAttribute("value") and n.kindOf("value") == "t"]
    dtypes = sorted({str(w.dtype).removeprefix("torch.") for w in weights if w.is_floating_point() and w.ndim >= 2})
    metadata = dict(device=str(device), torch_version=torch.__version__, matrix_dtypes=dtypes,
                    precision=" / ".join(dtypes), export=json.loads(extras["policy.json"] or "{}"))
    if torch.device(device).type == "cuda":
        metadata.update(gpu=torch.cuda.get_device_name(device), cuda_version=torch.version.cuda,
                        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)

    @torch.inference_mode()
    def choose(boards, masks):
        return model(torch.as_tensor(boards, dtype=torch.long, device=device),
                     torch.as_tensor(masks, dtype=torch.bool, device=device)).cpu().numpy()
    return choose, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=["oracle", "simple-teacher", "student", "deployed", "old-qwen"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--base", default=".runtime/qwen_base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--start-seed", type=int, required=True)
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--compare", type=Path, nargs="*", default=[])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or (args.policy not in ("oracle", "simple-teacher") and args.checkpoint is None):
        p.error("Use a new output path and provide the model checkpoint for learned policies")
    from src.paired_analysis import paired_scores
    from src.training_io import adapter_sha256, file_sha256

    fingerprint = None
    runtime = {}
    if args.policy == "student":
        from src.distill_policy import load_policy
        choose = load_policy(args.checkpoint, device=args.device).choose_batch
        fingerprint = file_sha256(args.checkpoint)
    elif args.policy == "deployed":
        choose, runtime = deployed_policy(args.checkpoint, args.device)
        fingerprint = file_sha256(args.checkpoint)
    elif args.policy == "old-qwen":
        from src.llm_common import generate_actions, load_model, load_tokenizer
        tokenizer = load_tokenizer(args.base)
        model = load_model(args.base, args.checkpoint, device=args.device,
                           dtype="bfloat16" if args.device == "cuda" else "float32")
        choose = lambda b, m: [a for a, _ in generate_actions(model, tokenizer, b, m, 3)]
        fingerprint = adapter_sha256(args.checkpoint)
    elif args.policy == "simple-teacher":
        from src.distill_teacher import simple_scores
        def choose(boards, masks):
            q = simple_scores(game.values_to_levels(boards))
            if not np.array_equal(np.isfinite(q), masks):
                raise ValueError("Teacher and environment legal moves differ")
            return q.argmax(1)
    else:
        choose = oracle_actions
    seeds = range(args.start_seed, args.start_seed + args.seeds)
    result = evaluate(choose, seeds, args.max_steps, args.batch_size, args.policy == "old-qwen")
    result.update(policy=args.policy, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  checkpoint_sha256=fingerprint, game_source_sha256=file_sha256(game.__file__),
                  start_seed=args.start_seed, seeds=args.seeds, batch_size=args.batch_size, **runtime)
    result["paired"] = {}
    for path in args.compare:
        reference = json.loads(path.read_text(encoding="utf-8"))
        if reference["max_steps"] != args.max_steps or sorted(e["seed"] for e in reference["episodes"]) != list(seeds):
            raise ValueError(f"Seed or step cap mismatch in {path}")
        result["paired"][str(path)] = paired_scores(reference["episodes"], result["episodes"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
