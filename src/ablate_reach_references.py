"""Evaluate four frozen one-move references on the final ablation seed block."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.benchmark_policy import deployed_policy, evaluate
from src.reach_td_kernel import TupleGPU
from src.training_io import file_sha256


FINAL = Path("results/models/reach2048_single/policy.pt")
PREVIOUS = Path("results/models/distilled_2048/policy.pt")
TD = Path("experiments/reach80/td_long/best.pt")
INITIAL_RUN = Path("experiments/reach80/td_tc_stable/training.json")
SEEDS = range(101000, 101200)
REFERENCES = ("full_qwen", "trained_td_sum", "initial_td_sum", "previous_qwen")


def native_policy(initial):
    model = TupleGPU.load(TD)
    details = dict(checkpoint=TD.as_posix(), checkpoint_sha256=file_sha256(TD),
                   precision="float32", native_cuda_kernel=True)
    if initial:
        # The first self-play stage started directly from the inherited row table.
        record = json.loads(INITIAL_RUN.read_text(encoding="utf-8"))
        args = record["args"]
        if any(args[key] is not None for key in ("resume", "warm_table", "fit_demos")):
            raise ValueError("Recorded training stage used a different initialization")
        base = Path(args["base"].replace("\\", "/"))
        if file_sha256(base) != record["initial_table_sha256"]:
            raise ValueError("Original row table checksum mismatch")
        np.testing.assert_array_equal(model.base.cpu().numpy(), np.load(base, allow_pickle=False))
        if (model.optimistic, model.goal_bonus, model.base_scale, model.stage_level) != (
                args["optimistic"], args["goal_bonus"], args["base_scale"], 0):
            raise ValueError("Native policy configuration differs from the initial training run")
        # TupleGPU uses this constant for every entry before its first TD update.
        value = model.optimistic / (8 * len(model.patterns))
        model.weights.fill_(value)
        details.update(reset_weight_value=value, retained_row_table_sha256=file_sha256(base),
                       initial_run=INITIAL_RUN.as_posix(), initial_run_sha256=file_sha256(INITIAL_RUN))
    return model.choose_batch, details


def run(name, directory):
    output = directory / f"{name}.json"
    if output.exists():
        raise FileExistsError(output)
    if name in ("full_qwen", "previous_qwen"):
        path = FINAL if name == "full_qwen" else PREVIOUS
        choose, runtime = deployed_policy(path, "cuda")
        if runtime["matrix_dtypes"] != ["float32"]:
            raise ValueError("Expected FP32 TorchScript weights")
        details = dict(runtime, checkpoint=path.as_posix(), checkpoint_sha256=file_sha256(path))
    else:
        choose, details = native_policy(name == "initial_td_sum")

    start = perf_counter()
    result = evaluate(choose, SEEDS, 2000, 24)
    games = result["episodes"]
    if [e["seed"] for e in games] != list(SEEDS) or any(e["fallback_moves"] or e["no_op_count"] for e in games):
        raise ValueError("Incomplete seed block or illegal move")
    details.update(device="cuda", gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                   cuda_version=torch.version.cuda, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    result.update(policy=name, batch_size=24, start_seed=SEEDS.start, seeds=len(SEEDS),
                  wall_seconds=perf_counter()-start, search_depth=1, **details)
    directory.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"{name} {json.dumps(result['summary'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", choices=REFERENCES, action="append", help="Defaults to all four")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in args.variant or REFERENCES:
        run(name, args.out)


if __name__ == "__main__":
    main()
