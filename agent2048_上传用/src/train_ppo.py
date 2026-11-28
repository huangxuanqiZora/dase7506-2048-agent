"""Train a masked PPO (MaskablePPO) agent on the 2048 environment (CPU friendly)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from sb3_contrib import MaskablePPO

from src.paths import MODELS_DIR, RESULTS_DIR
from src.wrappers import NUM_CHANNELS, make_env
from src.evaluate import evaluate, make_ppo_policy


class BoardCNNExtractor(BaseFeaturesExtractor):
    """A 3x3 CNN trunk (4x4 boards do not suit the default NatureCNN)."""

    def __init__(self, observation_space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        in_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.cnn(observations)


class PeriodicEvalCallback(BaseCallback):
    """Evaluate on fixed seeds, persist CSV rows, and checkpoint the best model."""

    def __init__(
        self,
        eval_freq: int,
        eval_seeds: list[int],
        max_steps: int,
        tag: str,
        out_dir: Path,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.eval_seeds = eval_seeds
        self.max_steps = max_steps
        self.tag = tag
        self.out_dir = out_dir
        self.last_eval = 0
        self.best_mean = -float("inf")
        self.csv_path = out_dir / f"curve_{tag}.csv"
        self.ckpt_dir = out_dir / "checkpoints" / tag
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        "timesteps",
                        "mean_score",
                        "median_score",
                        "best_max_tile",
                        "reach_2048_rate",
                        "truncation_rate",
                        "mean_steps",
                        "no_op_rate",
                    ]
                )

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval < self.eval_freq:
            return True
        self.last_eval = self.num_timesteps
        t0 = time.time()
        res = evaluate(
            make_ppo_policy(self.model, deterministic=True),
            self.eval_seeds,
            max_steps=self.max_steps,
        )
        s = res["summary"]
        row = [
            self.num_timesteps,
            s["mean_score"],
            s["median_score"],
            s["best_max_tile"],
            s["reach_2048_rate"],
            s["truncation_rate"],
            s["mean_steps"],
            s["no_op_rate"],
        ]
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        self.model.save(self.ckpt_dir / "latest.zip")
        if s["mean_score"] > self.best_mean:
            self.best_mean = s["mean_score"]
            self.model.save(self.ckpt_dir / "best.zip")
        if self.verbose:
            print(
                f"[eval@{self.num_timesteps}] mean={s['mean_score']:.1f} "
                f"median={s['median_score']:.0f} best_tile={s['best_max_tile']} "
                f"2048={s['reach_2048_rate']:.2f} ({time.time() - t0:.1f}s)"
            )
        if self.logger is not None:
            self.logger.record("eval/mean_score", s["mean_score"])
            self.logger.record("eval/best_max_tile", s["best_max_tile"])
            self.logger.record("eval/reach_2048_rate", s["reach_2048_rate"])
        return True


def build_vec_env(args):
    shaping = {
        "w_empty": args.w_empty,
        "w_new_max": args.w_new_max,
        "w_corner": args.w_corner,
        "w_merge": args.w_merge,
        "step_penalty": args.step_penalty,
    }

    def make(rank: int):
        return make_env(
            max_steps=args.max_steps,
            reward_mode=args.reward_mode,
            seed=args.seed + rank,
            shaping=shaping,
            encode=True,
            reward_scale=args.reward_scale,
            gamma=args.gamma,
            w_potential=args.w_potential,
        )

    venv = DummyVecEnv([lambda i=i: make(i) for i in range(args.n_envs)])
    venv = VecMonitor(venv)
    venv.seed(args.seed)
    return venv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--reward-mode", choices=["score", "shaped", "potential"], default="score")
    parser.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--w-empty", type=float, default=0.5)
    parser.add_argument("--w-new-max", type=float, default=5.0)
    parser.add_argument("--w-corner", type=float, default=0.1)
    parser.add_argument("--w-merge", type=float, default=0.05)
    parser.add_argument("--step-penalty", type=float, default=0.0)
    parser.add_argument("--w-potential", type=float, default=0.01)
    parser.add_argument("--reward-scale", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--init-from", default=None, help="distilled .pt policy to warm-start from")
    parser.add_argument("--freeze-trunk", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()

    import torch

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.init_from:
        args.arch = "cnn"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)

    venv = build_vec_env(args)

    if args.init_from:
        # Distillation-initialised PPO: the CNN trunk and the action head start
        # from the distilled teacher, so the policy begins at teacher quality.
        policy = "CnnPolicy"
        policy_kwargs = dict(
            features_extractor_class=BoardCNNExtractor,
            features_extractor_kwargs=dict(features_dim=256),
            net_arch=[],
        )
    else:
        policy_kwargs = dict(net_arch=[256, 256])
        policy = "MlpPolicy"
        if args.arch == "cnn":
            policy = "CnnPolicy"
            policy_kwargs = dict(
                features_extractor_class=BoardCNNExtractor,
                features_extractor_kwargs=dict(features_dim=256),
                net_arch=[256],
            )

    if args.resume:
        model = MaskablePPO.load(args.resume, env=venv, device=args.device)
    else:
        model = MaskablePPO(
            policy,
            venv,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            verbose=args.verbose,
            seed=args.seed,
            device=args.device,
        )

    if args.init_from:
        from src.nets import load_policy

        teacher, _ = load_policy(args.init_from)
        model.policy.features_extractor.cnn.load_state_dict(teacher.trunk.state_dict())
        model.policy.action_net.load_state_dict(teacher.head.state_dict())
        if args.freeze_trunk:
            for param in model.policy.features_extractor.parameters():
                param.requires_grad = False
        print(f"initialised PPO policy from {args.init_from}", flush=True)

    eval_seeds = list(range(2026, 2026 + args.eval_episodes))
    callback = PeriodicEvalCallback(
        eval_freq=args.eval_freq,
        eval_seeds=eval_seeds,
        max_steps=args.max_steps,
        tag=args.tag,
        out_dir=RESULTS_DIR,
        verbose=args.verbose,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
    elapsed = time.time() - t0
    final_path = MODELS_DIR / f"ppo_{args.tag}.zip"
    model.save(final_path)
    meta = {
        "tag": args.tag,
        "arch": args.arch,
        "reward_mode": args.reward_mode,
        "max_steps": args.max_steps,
        "n_envs": args.n_envs,
        "timesteps": args.timesteps,
        "seed": args.seed,
        "elapsed_sec": elapsed,
        "final_model": str(final_path),
        "args": vars(args),
    }
    (MODELS_DIR / f"ppo_{args.tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {elapsed:.1f}s -> {final_path}")


if __name__ == "__main__":
    main()
