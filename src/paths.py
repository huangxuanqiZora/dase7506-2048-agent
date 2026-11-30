"""Project paths and import shims.

The 2048 rule engine lives in ``games/2048`` (provided by a teammate).  Import
this module before importing anything from ``tile_rl`` or ``baseline`` so the
environment directory is on ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_DIR = PROJECT_ROOT / "games" / "2048"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
DATA_DIR = PROJECT_ROOT / "data"

for _p in (ENV_DIR,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

for _d in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DIRECTIONS = ("UP", "RIGHT", "DOWN", "LEFT")
SEED_START = 2026
EVAL_SEEDS = list(range(SEED_START, SEED_START + 100))
TRAIN_SEEDS = list(range(2026, 2126))
