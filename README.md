# Learning to Play 2048: Masked PPO vs. Search Distillation

This repository contains the code, seeds and evaluation harness for an agent
that learns to play **2048** on commodity CPU hardware. It is the 2048 component
of a DASE7506 final project on game-playing agents.

**Repository:** https://github.com/huangxuanqiZora/dase7506-2048-agent

The project compares four families of policies under one evaluation protocol:

1. **Non-learning search baselines** — random, greedy, one-ply heuristic and
   depth-limited expectimax.
2. **Model-free reinforcement learning** — masked Proximal Policy Optimization
   (MaskablePPO) with one-hot board encoding, action masking, reward scaling,
   dense reward shaping and potential-based shaping.
3. **Search distillation** — behavioural cloning of an expectimax teacher into a
   compact convolutional policy, followed by DAgger rounds on the student's own
   state distribution.
4. **LLM policy** — LoRA supervised fine-tuning of Qwen2.5-0.5B-Instruct on the
   teacher states, evaluated as a text-in/text-out agent through the
   environment's chat interface.

## Headline results

> Numbers below are produced by `src/evaluate.py` on 100 held-out seeds
> `2026..2125` with a 5,000-step cap. See `results/eval_*.json`.

| Policy | Mean score | Median | Best tile | 2048 rate |
|---|---:|---:|---:|---:|
| Random | 1125.0 | 1080 | 256 | 0.00 |
| Greedy | 3301.1 | 3218 | 512 | 0.00 |
| Heuristic (1-ply) | 17141.2 | 15960 | 4096 | 0.26 |
| Expectimax (d1) | 19239.6 | 16496 | 4096 | 0.34 |
| PPO (score, 0.35M) | 1591.0 | 1450 | 512 | 0.00 |
| PPO (shaped, 0.35M) | 1282.6 | 1222 | 256 | 0.00 |
| Distilled CNN (final) | 9968.8 | 8700 | 2048 | 0.02 |
| Distilled CNN (final) + TTA | 12748.3 | 12870 | 2048 | 0.08 |

The final distilled model (`results/models/distill_final.pt`) is trained on all
cached behavioural-cloning and DAgger data with eight-way symmetry augmentation.
TTA averages logits over the eight board symmetries at inference time.

### Distillation progression (100 seeds)

| Stage | Teacher agreement | Mean score | 2048 rate |
|---|---:|---:|---:|
| Behavioural cloning (60 teacher games, augmented) | 83.4% | 7920.6 | 0.01 |
| + DAgger round 1 | 83.8% | 10315.0 | 0.03 |
| + DAgger round 2 | 84.0% | 9870.4 | 0.01 |
| Final training on all data (100 epochs) | 85.9% | 9968.8 | 0.02 |
| Final + TTA | 85.9% | 12748.3 | 0.08 |

### Inference cost (CPU, single move)

| Policy | ms / move |
|---|---:|
| Random | 0.004 |
| Greedy | 0.122 |
| Heuristic (1-ply) | 0.885 |
| Expectimax (d1) | 7.857 |
| Distilled CNN | 0.466 |
| PPO (MLP) | 0.897 |
| LLM (Qwen 0.5B) | ~690 |

The distilled CNN is about **17x cheaper per move** than expectimax while
retaining roughly two thirds of its score, which is the main practical argument
for distillation. The 0.5B LLM is the slowest policy per move; its value here
is as an LLM-agent demonstration, not as a deployment option.

### LLM results (10 seeds: 2026–2035)

| Policy | Mean | Median | Best tile | 2048 | Fmt err | Illegal |
|---|---:|---:|---:|---:|---:|---:|
| Random | 1328.8 | 1296 | 256 | 0.00 | – | – |
| Greedy | 3408.0 | 3536 | 512 | 0.00 | – | – |
| Heuristic (1-ply) | 15504.4 | 15192 | 2048 | 0.10 | – | – |
| Expectimax (d1) | 21907.6 | 21468 | 2048 | 0.50 | – | – |
| LLM zero-shot | 1820.8 | 1620 | 256 | 0.00 | 0.00 | 0.00 |
| **LLM + LoRA SFT** | **1966.8** | **1772** | 256 | 0.00 | 0.00 | 0.00 |

LoRA SFT improves the mean by about 8% over zero-shot. Both LLMs follow the
output format with zero format errors and zero illegal moves, but remain below
greedy and far below search. The adapter is in
`results/models/llm_sft_qwen05b`; the evaluation JSONs are
`results/eval_llm_zeroshot.json` and `results/eval_llm_sft.json`.

Figures are written to `results/figures/`.

## Repository layout

```
games/2048/          rule engine + provided baseline + tests (teammate)
src/
  paths.py           project paths and import shim for games/2048
  game.py            board helpers, legal moves, heuristic, expectimax eval
  wrappers.py        one-hot encoder, reward shaping, env factory
  symmetry.py        D4 board symmetries and action permutations
  baselines.py       random / greedy / heuristic / expectimax policies
  nets.py            CNN and MLP policy heads for distillation
  evaluate.py        unified evaluation harness (+ TTA)
  train_ppo.py       MaskablePPO training with periodic held-out evaluation
  train_distill.py   teacher collection + behavioural cloning + DAgger
  train_final.py     final long training on all cached distillation data
  llm_common.py      Qwen loading, chat prompt, lenient parsing, fallback
  llm_data.py        convert cached states into chat-format SFT JSONL
  train_llm_sft.py   LoRA supervised fine-tuning of Qwen2.5-0.5B-Instruct
  evaluate_llm.py    LLM evaluation (score + format/illegal/fallback rates)
  cost.py            per-move inference-cost benchmark
  plots.py           report figures
data/                cached teacher / DAgger datasets (3 files included, ~0.5MB)
results/             evaluation JSONs, CSV curves, figures, inference cost
results/models/distill_final.pt   final distilled model (included, ~1.2MB)
report/              IEEE-style LaTeX report (submitted separately, not in this repo)
```

## Environment requirements

- Python **3.12** (tested on Windows 11 and CPU only)
- No GPU required; the PPO runs use a single CPU thread for PyTorch by default.

Create an isolated environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The rule engine is the MIT-licensed
[`gymnasium-2048`](https://github.com/Quentin18/gymnasium-2048) version 0.1.2.
`games/2048/tile_rl` is the small interface that exposes integer boards, action
masks, score statistics and a text interface.

## Reproducing the results

Run every command from the repository root. On Linux/macOS replace
`.venv\Scripts\python.exe` with `.venv/bin/python`.

### 0. Sanity check the rule engine

```powershell
$env:PYTHONPATH = "$PWD\games\2048"
.venv\Scripts\python.exe -m unittest discover -s games/2048/tests -v
Remove-Item Env:\PYTHONPATH
```

(Or `cd games\2048` and run `..\..\.venv\Scripts\python.exe -m unittest discover -s tests -v`.)

### 1. Non-learning baselines

```powershell
# Exact reproduction of the provided random baseline (mean 1125.04)
.venv\Scripts\python.exe -m src.evaluate --policy random --seeds 100 --tag random

.venv\Scripts\python.exe -m src.evaluate --policy greedy   --seeds 100 --tag greedy
.venv\Scripts\python.exe -m src.evaluate --policy heuristic --seeds 100 --tag heuristic

# Expectimax depth 1 is slow (about 10-20 seconds per game on a laptop CPU)
.venv\Scripts\python.exe -m src.evaluate --policy expectimax --depth 1 --seeds 100 --tag expectimax_d1
```

Each command writes `results/eval_<tag>.json`.

### 2. Masked PPO

```powershell
# Vanilla score reward (reported run: stopped at 0.35M CPU steps)
.venv\Scripts\python.exe -m src.train_ppo --tag ppo_score_5m --timesteps 350000 --reward-mode score --arch mlp

# Dense reward shaping (reported run: stopped at 0.35M CPU steps)
.venv\Scripts\python.exe -m src.train_ppo --tag ppo_shaped_10m --timesteps 350000 --reward-mode shaped --arch mlp

# Optional: potential-based shaping (policy preserving)
.venv\Scripts\python.exe -m src.train_ppo --tag ppo_potential --timesteps 350000 --reward-mode potential --arch mlp

# Optional: warm-start PPO from a distilled policy and fine-tune
.venv\Scripts\python.exe -m src.train_ppo --tag ppo_from_distill --timesteps 350000 --init-from results/models/distill_final.pt --freeze-trunk
```

The training callback evaluates on 10 fixed seeds every 50,000 steps and writes
`results/curve_<tag>.csv`, plus checkpoints under
`results/checkpoints/<tag>/best.zip`. Final models are saved to
`results/models/ppo_<tag>.zip`.

Evaluate a trained model (the reported PPO numbers use the best checkpoint):

```powershell
.venv\Scripts\python.exe -m src.evaluate --policy ppo --model results/checkpoints/ppo_score_5m/best.zip --seeds 100 --tag ppo_score
```

> On a 4-core laptop, PPO is the bottleneck. Longer runs (5M/10M steps) are
> possible but were not needed for the reported comparison; start them in the
> background and leave them overnight if you want to push the curve further.

### 3. Search distillation (behavioural cloning + DAgger)

The headline model uses eight-way symmetry augmentation (on by default) and a
final longer training pass over all cached data:

```powershell
# Round 0 + two DAgger rounds with symmetry augmentation
.venv\Scripts\python.exe -m src.train_distill --tag d1aug --arch cnn --games 60 --dagger-games 30 --rounds 3 --depth 1 --epochs 40

# Final model: 100 epochs on all cached BC + DAgger data
.venv\Scripts\python.exe -m src.train_final
```

This will:

1. Generate ~60 teacher games with expectimax depth 1 and cache them in
   `data/teacher_d1aug_r0.npz`.
2. Train a CNN by masked cross-entropy on the teacher actions, with random D4
   symmetry augmentation.
3. Run DAgger rounds: the student plays, the teacher labels every visited state,
   and the model is retrained on the growing dataset.
4. Train the final model on all cached data for 100 epochs.

Outputs:

- `results/models/distill_d1aug_r{0,1,2}.pt`
- `results/models/distill_final.pt`
- `results/distill_d1aug_report.json` (per-round evaluation)

Evaluate a distilled model, with and without symmetry-averaged inference:

```powershell
.venv\Scripts\python.exe -m src.evaluate --policy distilled --model results/models/distill_final.pt --seeds 100 --tag distill_final

.venv\Scripts\python.exe -m src.evaluate --policy distilled --model results/models/distill_final.pt --tta --seeds 100 --tag distill_final_tta
```

### 4. Figures

```powershell
.venv\Scripts\python.exe -m src.plots
```

Writes `fig_learning_curves.png`, `fig_model_comparison.png`,
`fig_max_tile_hist.png`, `fig_reach_rates.png` and `fig_distill_rounds.png` to
`results/figures/`.

### 5. Report

The written report is submitted as a separate PDF and is not included in this
repository (`report/` is git-ignored). The LaTeX source is kept locally; build it
with `pdflatex main.tex` (twice) inside `report/` if needed.

### 6. LLM policy (Qwen + LoRA)

This is the LLM component required by the group project: a small language model
is fine-tuned to play 2048 through the same chat interface used by the text
baselines.

Install the extra dependencies (on top of `requirements.txt`):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-llm.txt
```

Build chat-format SFT data from the cached teacher/DAgger states (5,000 examples
by default; the raw caches contain ~91k states):

```powershell
.venv\Scripts\python.exe -m src.llm_data --max-samples 5000
```

LoRA fine-tune Qwen2.5-0.5B-Instruct (CPU; about 4 hours for 5k examples on a
4-core laptop):

```powershell
.venv\Scripts\python.exe -m src.train_llm_sft --data data/llm_sft.jsonl ^
    --epochs 1 --batch-size 2 --grad-accum 4 --threads 4 ^
    --out results/models/llm_sft_qwen05b
```

Evaluate the zero-shot model and the LoRA adapter on 10 held-out seeds:

```powershell
.venv\Scripts\python.exe -m src.evaluate_llm --seeds 10 --tag llm_zeroshot

.venv\Scripts\python.exe -m src.evaluate_llm --adapter results/models/llm_sft_qwen05b ^
    --seeds 10 --tag llm_sft
```

The evaluator reports the usual score/tile metrics plus `format_error_rate`,
`illegal_rate`, `llm_valid_rate` and `ms_per_move`. Invalid or illegal LLM
outputs fall back to a random legal move by default (`--fallback heuristic` uses
the one-ply heuristic instead). On this CPU, a 0.5B model takes about 0.7s per
move, so a 10-game evaluation takes roughly 20-60 minutes depending on how long
the games last.

> Note: full-episode RL (GRPO/PPO) for a 0.5B model is not practical on CPU.
> Use a GPU for the DAgger + RL stages below.

### 7. Kaggle GPU post-training (SFT → DAgger → RLVR)

On a GPU (e.g. Kaggle T4 x2), the whole LLM post-training pipeline runs in one
script:

```bash
git clone https://github.com/huangxuanqiZora/dase7506-2048-agent.git
cd dase7506-2048-agent
pip install -q -r requirements.txt -r requirements-llm.txt
python scripts/kaggle_llm_posttrain.py
```

It runs SFT (5k examples, 2 epochs), one DAgger round, a 200-step GRPO/RLVR run
with the real per-move reward, evaluates zero-shot/SFT/DAgger/RL on 10 seeds,
and writes `/kaggle/working/llm_posttrain.zip` with the adapters and results.
The individual stages are `src/llm_dagger.py` and `src/llm_rl.py`.

## Evaluation protocol

- **Seeds:** `2026..2125` (100 episodes). The PPO callback monitors the first 10
  of these seeds (2026–2035), so model selection partially overlaps the final
  test set; this is noted as a limitation in the report. Teacher data uses
  seeds `10000+`, disjoint from evaluation.
- **Step cap:** 5,000 actions per episode. Random play terminates naturally at
  about 120 actions, so the random reference is unaffected.
- **Metrics:** final score, maximum tile, 2048 reach rate, truncation rate,
  illegal-move rate, and the maximum-tile histogram.
- **Fairness:** every policy is evaluated with the same seeds, step cap and
  rule engine.

## Design notes

- **Observation:** `16 x 4 x 4` one-hot tensor. Channel 0 is empty; channel `k`
  is a tile of value `2^k` (clipped at `2^15`). The raw environment exposes tile
  values, so we convert to exponents before encoding.
- **Action masking:** `TileEnv.action_masks()` returns a boolean mask; the
  MaskablePPO policy never samples an illegal move, so `no_op_rate` is zero
  during training and evaluation. The environment still counts illegal actions
  if a policy returns one, which is why the metric is reported.
- **Reward scaling:** merge scores can be in the hundreds; we multiply by
  `0.01` so the value function is well conditioned. Evaluation always uses the
  raw score from `info["score"]`.
- **Reward shaping:** the `shaped` mode adds empty-cell, new-max, corner and
  merge-potential terms. The `potential` mode uses
  `r + lambda * (gamma * Phi(s') - Phi(s))`, which is policy-preserving.
- **Distillation:** the teacher is expectimax depth 1. BC uses masked
  cross-entropy; DAgger labels the student's visited states. The student is a
  small CNN (`BoardCNN`) with one forward pass per move.

## Hardware and runtime (tested)

| Component | Machine | Approx. time |
|---|---|---|
| Rule-engine tests | i5-1135G7, 4 cores | < 1 s |
| Random / greedy, 100 seeds | CPU | 15-30 s |
| Heuristic, 100 seeds | CPU | ~2 min |
| Expectimax d1, 100 seeds | CPU | ~15-30 min |
| PPO, 1M steps | CPU, 8 envs | ~1-2 h |
| Teacher collection, 60 games | CPU | ~15 min |
| BC + 2 DAgger rounds | CPU | ~20-30 min |

Timings scale with CPU contention. The code is single-threaded for PyTorch by
default (`--threads 1`).

## Data

No external dataset is required. The rule engine is bundled in `games/2048`.
Teacher trajectories are generated from the expectimax policy and cached in
`data/`; they are deterministic given the seeds and can be regenerated by the
commands above.

The three cached files used in the reported run are included for convenience
(`teacher_d1aug_r0.npz`, `dagger_d1aug_r1.npz`, `dagger_d1aug_r2.npz`, about
0.5MB total), so ablations can reuse them instead of re-running expectimax. The
final distilled model is included at `results/models/distill_final.pt`.

## Licence and attribution

`games/2048` wraps the MIT-licensed `gymnasium-2048` rule engine (version
0.1.2). The wrappers, baselines, PPO training, distillation and evaluation code
in `src/` are original to this project. See `games/2048/README.md` for the
original interface notes.

## Contributing

This is a course project. If you extend it, keep the evaluation seeds and step
cap fixed so numbers remain comparable, and report the exact command used.
