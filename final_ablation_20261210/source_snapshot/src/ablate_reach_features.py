"""Evaluate inference-time feature removals on a frozen one-slide TupleQwen policy."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.benchmark_policy import deployed_policy, evaluate
from src.distill_policy import load_policy
from src.export_policy import BoardMoves
from src.reach_td_qwen import TupleQwen
from src.training_io import file_sha256


REMOVALS = {"no_tuples": (2, 3, 4, 5), "no_gain": (0,), "no_row": (1,), "no_goal": (6,)}


class FeatureKnockout(nn.Module):
    def __init__(self, model, removed):
        super().__init__()
        self.model = model
        keep = torch.ones(7)
        for index in removed:
            keep[index] = 0
        self.register_buffer("keep", keep)

    def forward(self, levels, legal):
        parts = self.model.raw_inputs(levels) * self.keep
        features = self.model.normalize_inputs(parts, legal)
        return self.model.readout(self.model.hidden(features)).squeeze(-1).masked_fill(~legal, -1e9)


class FeatureSum(nn.Module):
    """Use the same seven normalized legal-move features as the Qwen decoder."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, levels, legal):
        return self.model.inputs(levels, legal).sum(-1).masked_fill(~legal, -1e9)


@torch.no_grad()
def load_frozen(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    policy = manifest_path.parent / manifest["binary"]
    parent, td, qwen = (Path(manifest[key].replace("\\", "/")) for key in ("parent", "td_teacher", "trained_qwen"))
    for path, key in ((policy, "sha256"), (parent, "parent_sha256"), (td, "td_teacher_sha256"), (qwen, "qwen_sha256")):
        if file_sha256(path) != manifest[key]:
            raise ValueError(f"Checkpoint mismatch: {path}")
    model = TupleQwen(load_policy(parent, "cpu"), torch.load(td, map_location="cpu", weights_only=True))
    trained = torch.load(qwen, map_location="cpu", weights_only=True)
    if trained["weights"].keys() != dict(model.named_parameters()).keys():
        raise ValueError("Missing or extra Qwen parameters")
    if (trained["parent_sha256"], trained["td_sha256"]) != (manifest["parent_sha256"], manifest["td_teacher_sha256"]):
        raise ValueError("Qwen provenance mismatch")
    for name, param in model.named_parameters():
        param.copy_(trained["weights"][name])
    return model.eval(), policy, manifest


def cuda_policy(scorer):
    # Match the deployment trace (CPU export, FP32 graph loaded on CUDA).
    module = BoardMoves(scorer).eval()
    example = torch.full((5, 4, 4), 2), torch.ones(5, 4, dtype=torch.bool)
    traced = torch.jit.freeze(torch.jit.trace(module, example, check_trace=False))
    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    buffer.seek(0)
    cuda = torch.jit.load(buffer, map_location="cuda").eval()

    def choose(boards, legal):
        return cuda(torch.as_tensor(boards, dtype=torch.long, device="cuda"),
                    torch.as_tensor(legal, dtype=torch.bool, device="cuda")).cpu().numpy()
    return choose


def probe_boards():
    # Use real training boards for parity only, plus constructed first-goal and terminal masks.
    with np.load("experiments/reach80/td_demo/train.npz", allow_pickle=False) as data:
        levels = data["levels"]
        ix = np.random.default_rng(10615).choice(len(levels), 2048, replace=False)
        ranks, masks = levels[ix].astype(np.int64), data["masks"][ix].astype(bool)
    extra = np.zeros((3, 4, 4), dtype=np.int64)
    extra[0, 0, :2] = 10
    extra[1, :, 0] = [1, 10, 10, 2]
    extra[2] = [[1, 2, 1, 2], [2, 1, 2, 1]] * 2
    ranks = np.concatenate((ranks, extra))
    masks = np.vstack((masks, [[False, True, True, True], [True, True, True, False], [False]*4]))
    return np.where(ranks == 0, 0, 1 << ranks), masks


def write_new(path, data):
    with path.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/models/reach2048_single/model.json"))
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feature-sum-only", action="store_true",
                        help="Append just the matched feature-sum control to an existing feature run.")
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=args.feature_sum_only)
    if (args.out / "feature_sum.json").exists():
        parser.error("The feature sum result already exists.")
    model, policy, manifest = load_frozen(args.manifest)
    deployed, runtime = deployed_policy(policy, "cuda")
    complete = cuda_policy(FeatureKnockout(model, ()))
    boards, masks = probe_boards()
    starts = range(0, len(boards), args.batch_size)
    def probe(choose):
        return np.concatenate([choose(boards[i:i + args.batch_size], masks[i:i + args.batch_size]) for i in starts])

    reference = probe(deployed)
    np.testing.assert_array_equal(probe(complete), reference)
    if reference[-1] != -1:
        raise ValueError("Terminal input must return -1")
    del complete, deployed
    metadata = dict(checkpoint=str(policy), checkpoint_sha256=manifest["sha256"], qwen_sha256=manifest["qwen_sha256"],
                    td_sha256=manifest["td_teacher_sha256"], parent_sha256=manifest["parent_sha256"],
                    start_seed=args.start_seed, seeds=args.games, batch_size=args.batch_size, **runtime)
    parity = dict(boards=len(boards), source="2048 sampled training boards (rng 10615), two first-goal boards and one terminal",
                  full_feature_actions_matched=len(reference), terminal_action=int(reference[-1]),
                  knockout_action_differences_on_probe={}, **metadata)
    seeds = range(args.start_seed, args.start_seed + args.games)
    choose_sum = cuda_policy(FeatureSum(model))
    sum_result = evaluate(choose_sum, seeds, args.max_steps, args.batch_size)
    sum_result.update(policy="feature_sum", intervention="use sum of the same seven normalized features instead of the Qwen scorer",
                      probe_action_differences_vs_qwen=int(np.sum(probe(choose_sum) != reference)), **metadata)
    write_new(args.out / "feature_sum.json", sum_result)
    print("feature_sum", sum_result["summary"], flush=True)
    del choose_sum
    if args.feature_sum_only:
        return
    for name, removed in REMOVALS.items():
        choose = cuda_policy(FeatureKnockout(model, removed))
        parity["knockout_action_differences_on_probe"][name] = int(np.sum(probe(choose) != reference))
        result = evaluate(choose, seeds, args.max_steps, args.batch_size)
        result.update(policy=name, removed_raw_feature_indices=removed, intervention="zero before centering and normalization",
                      **metadata)
        write_new(args.out / f"{name}.json", result)
        print(name, result["summary"], flush=True)
        del choose
    write_new(args.out / "parity.json", parity)


if __name__ == "__main__":
    main()
