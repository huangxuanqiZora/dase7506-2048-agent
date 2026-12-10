"""Compare a DAgger parent and its RL child on paired games and identical parent-visited boards."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from src import game
from src.baselines import ExpectimaxPolicy
from src.evaluate_llm import action_diagnostics, summarize_diagnostics
from src.llm_common import generate_actions, load_model, load_tokenizer, parse_strict
from src.training_io import adapter_sha256, file_sha256


def require_equal(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} mismatch: {actual!r} != {expected!r}")


def validate_pair(protocol, before, after, training):
    planned = protocol["args"]
    expected = sorted(protocol["held_out_seeds"])
    require_equal("planned seeds", expected, list(range(planned["start_seed"], planned["start_seed"] + planned["seeds"])))
    shared = ["model_id", "format_protocol", "max_steps", "max_new_tokens", "dtype", "device",
              "episode_batch_size", "do_sample", "fallback", "w_potential", "seeds", "start_seed", "threads"]
    for key in shared:
        require_equal(key, after[key], before[key])
    for key in ["model_id", "start_seed", "seeds", "device", "max_steps", "episode_batch_size"]:
        require_equal("protocol " + key, before[key], planned[key])
    require_equal("dtype", before["dtype"], protocol["dtype"])
    require_equal("greedy decoding", before["do_sample"], False)
    require_equal("training base model", training["args"]["model_id"], before["model_id"])
    require_equal("training reward weight", training["args"]["w_potential"], before["w_potential"])
    require_equal("optimizer steps", training["optimizer_steps"], planned["rl_steps"])
    for data, expected_hash in [(before, training["parent_adapter_sha256"]), (after, training["adapter_sha256"])]:
        require_equal("evaluated seeds", sorted(e["seed"] for e in data["episodes"]), expected)
        require_equal("adapter provenance", data["adapter_sha256"], expected_hash)
        require_equal("on-disk adapter", adapter_sha256(data["adapter"]), expected_hash)


def paired_scores(before_episodes, after_episodes):
    before = {e["seed"]: e["score"] for e in before_episodes}
    after = {e["seed"]: e["score"] for e in after_episodes}
    pairs = [dict(seed=s, before=before[s], after=after[s], delta=after[s] - before[s]) for s in sorted(before)]
    deltas = np.array([p["delta"] for p in pairs])
    # Resample whole matched games as the unit, preserving the two policy scores for each seed.
    rng = np.random.default_rng(0)
    means = rng.choice(deltas, size=(10000, len(pairs)), replace=True).mean(axis=1)
    return {
        "games": len(pairs), "mean_before": float(np.mean(list(before.values()))),
        "mean_after": float(np.mean(list(after.values()))), "mean_delta": float(deltas.mean()),
        "mean_delta_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "bootstrap": {"unit": "paired episode seed", "method": "percentile", "samples": 10000, "rng_seed": 0},
        "wins": int(sum(deltas > 0)), "ties": int(sum(deltas == 0)), "losses": int(sum(deltas < 0)),
        "episodes": pairs,
    }


def read_probe(path, before):
    provenance = before["probe"]
    require_equal("probe digest", file_sha256(path), provenance["sha256"])
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("boards", "masks", "actions", "raw", "seeds", "steps")}
    expected = [
        (e["seed"], t) for e in sorted(before["episodes"], key=lambda e: e["seed"])
        for t in range(0, e["steps"], provenance["stride"])
    ]
    require_equal("sampled seed and step", list(zip(arrays["seeds"], arrays["steps"], strict=True)), expected)
    n = len(expected)
    require_equal("probe rows", provenance["rows"], n)
    for key, shape in [("boards", (n, 4, 4)), ("masks", (n, 4)), ("actions", (n,)), ("raw", (n,))]:
        require_equal("probe " + key, arrays[key].shape, shape)
    for idx, text in enumerate(arrays["raw"]):
        parsed = parse_strict(str(text))
        require_equal("probe raw action", int(arrays["actions"][idx]), -1 if parsed is None else parsed)
    return arrays


def training_panel(path, log, meta, held_out):
    require_equal("RL training data digest", file_sha256(path), meta["data_sha256"])
    with log.open(encoding="utf-8") as f:
        groups = [json.loads(line) for line in f if line.strip()]
    require_equal("logged prompt groups", len(groups), meta["prompt_groups"])
    ids = np.array(sorted({g["row_id"] for g in groups}), dtype=np.int64)
    require_equal("unique RL rows", len(ids), meta["unique_prompt_rows"])
    with np.load(path, allow_pickle=False) as source:
        levels, masks = source["levels"], source["masks"]
        if np.intersect1d(source["episode_seeds"], held_out).size:
            raise ValueError("training and held-out trajectory seeds overlap")
        if ids.size == 0 or ids.min() < 0 or ids.max() >= len(levels):
            raise ValueError("logged row_id outside the training cache")
        for group in groups:
            row = group["row_id"]
            for text, reward in zip(group["completions"], group["rewards"], strict=True):
                action = parse_strict(text)
                actual = (-1.0 if action is None or not masks[row, action] else
                          game.move_reward(levels[row], action, meta["args"]["w_potential"]))
                if not np.isclose(actual, reward, rtol=1e-6, atol=1e-7):
                    raise ValueError(f"logged reward differs from source board on row {row}")
        return {"row_ids": ids, "boards": game.levels_to_values(levels[ids]), "masks": masks[ids].astype(bool)}


def infer_actions(evaluation, panels):
    import torch

    torch.set_num_threads(evaluation["threads"])
    tok = load_tokenizer(evaluation["model_id"])
    model = load_model(evaluation["model_id"], evaluation["adapter"], evaluation["dtype"], evaluation["device"])
    batch = evaluation["episode_batch_size"]
    outputs = {}
    for name, panel in panels.items():
        actions = []
        for offset in range(0, len(panel["boards"]), batch):
            rows = slice(offset, offset + batch)
            generated = generate_actions(model, tok, panel["boards"][rows], panel["masks"][rows], evaluation["max_new_tokens"])
            actions.extend(action if action is not None else -1 for action, _ in generated)
        outputs[name] = np.array(actions, dtype=np.int8)
    return outputs


def fixed_board_comparison(probe, before_actions, after_actions, weight, teacher_actions):
    # Both policies decode in the same batch layout so changes in greedy ties due to precision
    # or padding shape do not enter the before/after comparison.
    before_counts, after_counts, switches = defaultdict(Counter), defaultdict(Counter), Counter()
    for board, mask, old, new, teacher in zip(
        probe["boards"], probe["masks"], before_actions, after_actions, teacher_actions, strict=True
    ):
        levels = game.values_to_levels(board)
        stage, old_metrics = action_diagnostics(levels, mask, int(old), weight)
        _, new_metrics = action_diagnostics(levels, mask, int(new), weight)
        old_metrics["teacher_hits"] += int(old == teacher)
        new_metrics["teacher_hits"] += int(new == teacher)
        before_counts[stage].update(old_metrics)
        after_counts[stage].update(new_metrics)
        switches[stage] += int(old != new)
    before = summarize_diagnostics([{"reward_diagnostics": before_counts}])
    after = summarize_diagnostics([{"reward_diagnostics": after_counts}])
    switches["all"] = sum(switches.values())
    stats = {}
    for stage, a in before.items():
        b = after[stage]
        stats[stage] = {
            "before": a, "after": b, "action_changes": switches[stage],
            "optimal_rate_delta": b["optimal_rate"] - a["optimal_rate"],
            "mean_one_step_reward_delta": b["mean_model_reward"] - a["mean_model_reward"],
            "depth1_teacher_top1_rate_before": a["teacher_hits"] / a["steps"],
            "depth1_teacher_top1_rate_after": b["teacher_hits"] / b["steps"],
            "informative_optimal_rate_delta": (
                b["informative_optimal_rate"] - a["informative_optimal_rate"] if a["informative_steps"] else None
            ),
        }
    all_legal = probe["masks"].all(axis=1)
    return {
        "boards": len(before_actions),
        "policy_comparison": "both models greedily decoded on identical boards and batch layouts",
        "by_stage": stats,
        "all_four_legal_boards": {
            "boards": int(sum(all_legal)), "action_order": ["UP", "RIGHT", "DOWN", "LEFT"],
            "action_counts": {
                name: [int(np.sum(actions[all_legal] == a)) for a in range(4)]
                for name, actions in [("before", before_actions), ("after", after_actions), ("teacher", teacher_actions)]
            },
            "before_unparseable": int(np.sum(before_actions[all_legal] == -1)),
            "after_unparseable": int(np.sum(after_actions[all_legal] == -1)),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    root = ap.parse_args().run_dir
    out = root / "paired.json"
    fixed_out = root / "paired_probe.npz"
    if out.exists() or fixed_out.exists():
        ap.error("paired.json and paired_probe.npz must both be new files")
    protocol, before, after, meta = [
        json.loads((root / filename).read_text(encoding="utf-8"))
        for filename in ["protocol.json", "before.json", "after.json", "rl/train_meta.json"]
    ]
    validate_pair(protocol, before, after, meta)
    probe = read_probe(root / "before_boards.npz", before)
    log = root / "rl/reward_groups.jsonl"
    panels = {
        "fixed_parent_boards": probe,
        "fixed_rl_training_boards": training_panel(meta["args"]["data"], log, meta, protocol["held_out_seeds"]),
    }
    old = infer_actions(before, panels)
    new = infer_actions(after, panels)
    teacher = ExpectimaxPolicy(depth=1)
    report = {
        "parent_adapter_sha256": before["adapter_sha256"], "child_adapter_sha256": after["adapter_sha256"],
        "probe_sha256": before["probe"]["sha256"], "score": paired_scores(before["episodes"], after["episodes"]),
        "on_policy": {name: evaluation["summary"] for name, evaluation in [("before", before), ("after", after)]},
        "training": {k: meta[k] for k in ["optimizer_steps", "prompt_groups", "unique_prompt_rows",
                                         "nonconstant_reward_groups", "completion_count", "data_sha256"]},
    }
    teachers = {}
    for name, panel in panels.items():
        teachers[name] = np.array([
            teacher.choose_action(board, {"action_mask": mask})
            for board, mask in zip(panel["boards"], panel["masks"], strict=True)
        ], dtype=np.int8)
        report[name] = fixed_board_comparison(panel, old[name], new[name], before["w_potential"], teachers[name])
    held = "fixed_parent_boards"
    seen = "fixed_rl_training_boards"
    report[held]["parent_redecode_changed_actions"] = int(np.sum(old[held] != probe["actions"]))
    report["training"]["reward_group_log_sha256"] = file_sha256(log)
    with fixed_out.open("xb") as f:
        np.savez_compressed(
            f, seeds=probe["seeds"], steps=probe["steps"], before_actions=old[held],
            after_actions=new[held], teacher_actions=teachers[held],
            train_row_ids=panels[seen]["row_ids"], train_before_actions=old[seen],
            train_after_actions=new[seen], train_teacher_actions=teachers[seen],
            probe_sha256=report["probe_sha256"], parent_adapter_sha256=report["parent_adapter_sha256"],
            child_adapter_sha256=report["child_adapter_sha256"],
        )
    report["paired_probe_sha256"] = file_sha256(fixed_out)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Paired score delta {report['score']['mean_delta']:+.2f}; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
