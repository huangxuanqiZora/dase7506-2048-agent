"""Compare two GPU Qwen refits with identical teacher supervision and training boards."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.ablate_reach_features import FeatureKnockout, REMOVALS, cuda_policy, write_new
from src.benchmark_policy import evaluate
from src.distill_policy import load_policy
from src.reach_td_qwen import TupleQwen, train_ranker
from src.training_io import file_sha256


def tensor_digest(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


@torch.no_grad()
def training_set(model, files, test_start, test_end, seed):
    inputs, reduced_inputs, masks, labels = [], [], [], []
    sources = {}
    rng = np.random.default_rng(seed)
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            episode_ids = np.unique(data["episode_seeds"])
            if ((episode_ids >= test_start) & (episode_ids <= test_end)).any():
                raise ValueError(f"Training and evaluation overlap in {path}")
            levels = data["levels"]
            rows = rng.choice(len(levels), min(48000, len(levels)), replace=False)
            boards = torch.as_tensor(levels[rows], device="cuda", dtype=torch.long)
            legal = torch.as_tensor(data["masks"][rows], device="cuda", dtype=torch.bool)
            sources[str(path)] = dict(sha256=file_sha256(path), rows=len(rows),
                                      selected_row_ids_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                                      episode_seed_min_max=[int(episode_ids.min()), int(episode_ids.max())])
        for board, mask in zip(boards.split(512), legal.split(512)):
            raw = model.raw_inputs(board)
            full = model.normalize_inputs(raw, mask)
            inputs.append(full)
            labels.append(full.sum(-1))
            masks.append(mask)
            raw[..., list(REMOVALS["no_tuples"])] = 0
            reduced_inputs.append(model.normalize_inputs(raw, mask))
    return tuple(torch.cat(items) for items in (inputs, reduced_inputs, masks, labels)), sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("results/models/reach2048_single/model.json"))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    start, end = protocol["episode_splits_inclusive"]["test"]
    seed = protocol["refit_recipe"]["train_seed"]
    data_seed = protocol["refit_recipe"]["data_seed"]
    updates = protocol["refit_recipe"]["updates"]
    torch.set_num_threads(3)
    parent, td = (Path(manifest[key].replace("\\", "/")) for key in ("parent", "td_teacher"))
    data_paths = {Path(name.replace("\\", "/")): sha for name, sha in manifest["feature_training_inputs"].items()}
    expected = {parent: manifest["parent_sha256"], td: manifest["td_teacher_sha256"],
                **data_paths}
    for path, sha in expected.items():
        if file_sha256(path) != sha:
            raise ValueError(f"Input differs from frozen manifest at {path}")
    args.out.mkdir(parents=True, exist_ok=False)

    def new_model():
        torch.manual_seed(seed)
        return TupleQwen(load_policy(parent, "cpu"), torch.load(td, map_location="cpu", weights_only=True)).cuda()

    model = new_model()
    data, sources = training_set(model, data_paths, start, end, data_seed)
    full, reduced, masks, targets = data
    info = dict(training_files=sources, training_boards=len(masks), updates=updates, train_seed=seed,
                data_seed=data_seed, target_sha256=tensor_digest(targets), mask_sha256=tensor_digest(masks),
                full_inputs_sha256=tensor_digest(full), reduced_inputs_sha256=tensor_digest(reduced),
                parent_sha256=expected[parent], td_sha256=expected[td], device=torch.cuda.get_device_name(),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    write_new(args.out / "training.json", info)
    models = []
    for name, features, removed in (("full", full, ()), ("no_tuples", reduced, REMOVALS["no_tuples"])):
        if models:
            model = new_model()
        # The model initialization and the minibatch RNG are independently matched.
        torch.cuda.manual_seed(seed)
        train_ranker(model, features, masks, targets, updates)
        model = model.cpu()
        state = args.out / (name + ".pt")
        torch.save(dict(parent_sha256=expected[parent], td_sha256=expected[td], removed=list(removed),
                        weights={k: v.detach() for k, v in model.named_parameters()}), state)
        models.append((name, model, removed, file_sha256(state)))
        print(f"Saved {name} GPU refit", flush=True)
    for name, model, removed, weight_sha in models:
        with torch.inference_mode():
            choose = cuda_policy(FeatureKnockout(model, removed))
            result = evaluate(choose, range(start, end + 1), protocol["max_steps"], 24)
        result.update(policy=f"refit_{name}", removed_raw_feature_indices=list(removed), checkpoint_sha256=weight_sha,
                      start_seed=start, seeds=end-start+1, batch_size=24, training_record_sha256=file_sha256(args.out / "training.json"))
        write_new(args.out / (name + ".json"), result)
        print(name, result["summary"], flush=True)
        del choose


if __name__ == "__main__":
    main()
