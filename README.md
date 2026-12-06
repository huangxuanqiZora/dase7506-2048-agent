# 2048 LLM Agent: Qwen + LoRA SFT, DAgger and RLVR

**Repository:** https://github.com/huangxuanqiZora/dase7506-2048-agent

This repository contains the LLM component of a DASE7506 final project: a small
language model (Qwen2.5-0.5B-Instruct) learns to play 2048 through the game's
chat interface. The LLM is the policy: it reads the board and legal moves and
outputs one direction.

Random, greedy, heuristic and expectimax results are kept in `results/` for
reference; the PPO and CNN numbers are reported in the paper. Their training
code is not part of this LLM-only repository.

## Results (100 seeds, 2026-2125)

| Policy | Mean | Median | Best tile | 2048 |
|---|---:|---:|---:|---:|
| Random | 1125.0 | 1080 | 256 | 0% |
| Greedy | 3301.1 | 3218 | 512 | 0% |
| Heuristic (1-ply) | 17141.2 | 15960 | 4096 | 26% |
| Expectimax d1 (teacher) | 19239.6 | 16496 | 4096 | 34% |
| PPO (score) | 1591.0 | 1450 | 512 | 0% |
| PPO (shaped) | 1282.6 | 1222 | 256 | 0% |
| Distilled CNN | 11688.8 | 10794 | 2048 | 10% |
| **Qwen zero-shot (baseline)** | **2620.4** | 2444 | 512 | 0% |
| **Qwen final RL** | **4128.6** | **3390** | **1024** | 0% |

The LLM follows the output format with **0% format errors and 0% illegal moves**.
It beats random and greedy, but remains far below search: the teacher averages
19,239.6 and reaches 2048 in 34% of games. On the same 100 seeds, the final RL
model improves the zero-shot baseline by **+1,508.2 (+57.6%)**.

PPO and CNN numbers are reported from the paper; their training code is not in
this LLM-only repository. SFT and DAgger were training stages; their 10-seed
screening means were 3804.4 and 3275.2.

## Repository layout

```
games/2048/          rule engine, tests and text interface (teammate)
src/
  paths.py           project paths and import shim
  game.py            board helpers, legal moves, heuristic evaluation
  baselines.py       random / greedy / heuristic / expectimax (teacher)
  llm_common.py      Qwen loading, chat prompt, lenient parsing, fallback
  llm_data.py        cached teacher states -> chat-format SFT JSONL
  train_llm_sft.py   LoRA supervised fine-tuning
  llm_dagger.py      student LLM plays, teacher labels visited states
  llm_rl.py          single-step GRPO/RLVR with the real 2048 reward
  evaluate_llm.py    LLM evaluation + format/illegal/valid rates
data/                cached teacher/DAgger data (npz; JSONL is regenerated)
results/             evaluation JSONs and the final model adapter
scripts/
  kaggle_llm_posttrain.py   one-shot GPU pipeline (SFT -> DAgger -> RL -> eval)
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-llm.txt
```

On Kaggle or any GPU machine, **skip `torch` from `requirements.txt`** and use
the preinstalled CUDA build instead; otherwise pip may replace it with a CPU
wheel.

The rule engine is the MIT-licensed `gymnasium-2048` 0.1.2; `games/2048` is the
teammate's wrapper. No external dataset is needed: teacher states are generated
from the expectimax policy and cached in `data/`.

## Reproducing the LLM results

Run every command from the repository root. Replace `.venv\Scripts\python.exe`
with `.venv/bin/python` on Linux/macOS.

### 1. Build SFT data

```powershell
.venv\Scripts\python.exe -m src.llm_data --max-samples 5000
```

### 2. SFT (LoRA)

```powershell
.venv\Scripts\python.exe -m src.train_llm_sft --data data/llm_sft.jsonl ^
    --epochs 2 --batch-size 4 --grad-accum 2 --out results/models/llm_sft_5k
```

On a GPU add `--fp16`; on CPU add `--use-cpu`.

### 3. DAgger

```powershell
.venv\Scripts\python.exe -m src.llm_dagger --adapter results/models/llm_sft_5k ^
    --games 10 --device cpu --base-data data/llm_sft.jsonl ^
    --out-data data/llm_dagger_r1.jsonl --combined-data data/llm_combined.jsonl

.venv\Scripts\python.exe -m src.train_llm_sft --data data/llm_combined.jsonl ^
    --resume-adapter results/models/llm_sft_5k --epochs 1 --batch-size 4 ^
    --grad-accum 2 --out results/models/llm_dagger_5k
```

Use `--device cuda` and `--fp16` on a GPU.

### 4. RLVR (GRPO)

```powershell
.venv\Scripts\python.exe -m src.llm_rl --adapter results/models/llm_dagger_5k ^
    --samples 2000 --max-steps 200 --batch-size 2 --grad-accum 4 ^
    --num-generations 4 --out results/models/llm_rl_qwen05b
```

The reward is the real per-move merge score plus a small potential-based bonus.
On a machine with several GPUs, make one visible: `CUDA_VISIBLE_DEVICES=0`.

### 5. Evaluate

Final baseline and model (100 seeds, 2,000-step cap; this is the reported table):

```powershell
.venv\Scripts\python.exe -m src.evaluate_llm --seeds 100 --max-steps 2000 ^
    --max-new-tokens 3 --tag llm_zeroshot

.venv\Scripts\python.exe -m src.evaluate_llm --adapter results/models/llm_rl_qwen05b ^
    --seeds 100 --max-steps 2000 --max-new-tokens 3 --tag llm_rl
```

Intermediate SFT/DAgger screening (10 seeds, 600-step cap):

```powershell
.venv\Scripts\python.exe -m src.evaluate_llm --adapter results/models/llm_sft_5k ^
    --seeds 10 --max-steps 600 --max-new-tokens 3 --tag llm_sft_5k

.venv\Scripts\python.exe -m src.evaluate_llm --adapter results/models/llm_dagger_5k ^
    --seeds 10 --max-steps 600 --max-new-tokens 3 --tag llm_dagger_5k
```

Add `--device cuda` on a GPU.

### 6. One-shot Kaggle GPU run

On Kaggle with **GPU T4 x2** and **Internet on**:

```bash
git clone https://github.com/huangxuanqiZora/dase7506-2048-agent.git
cd dase7506-2048-agent
pip install -q gymnasium-2048==0.1.2 transformers==5.24.1 peft==0.22.0 \
    accelerate==1.16.0 datasets==5.2.0 trl==1.19.0
CUDA_VISIBLE_DEVICES=0 python scripts/kaggle_llm_posttrain.py
```

It runs SFT, DAgger, RLVR and evaluation, and writes
`/kaggle/working/llm_posttrain.zip`.

## Notes and limitations

- The final model is evaluated on 100 seeds with a 2,000-step cap; the SFT and
  DAgger stages were screened on 10 seeds and a 600-step cap. The 2048 reach
  rate is noisy at this scale.
- The LLM is trained on teacher states and then on its own DAgger states; RL is a
  short single-step RLVR pilot, not full-episode RL.
- The LLM does **not** beat expectimax: on 2048, a small LLM without inference-
  time search is far below a depth-1 search teacher. A hybrid (LLM + search) or
  a larger model would be needed.
- The final adapter is `results/models/llm_rl_qwen05b` (~17MB). The SFT and
  DAgger adapters are intermediate outputs and are regenerated by the commands
  above; they are not included to keep the repository small.
