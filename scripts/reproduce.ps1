# Reproduce the reported 2048 results on CPU.
# Usage (from the repository root):
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Create .venv first: python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt"
}

Write-Host "== Rule-engine tests =="
$env:PYTHONPATH = "$PWD\games\2048"
& $py -m unittest discover -s games/2048/tests
Remove-Item Env:\PYTHONPATH

Write-Host "== Non-learning baselines =="
& $py -m src.evaluate --policy random --seeds 100 --tag random
& $py -m src.evaluate --policy greedy --seeds 100 --tag greedy
& $py -m src.evaluate --policy heuristic --seeds 100 --tag heuristic
& $py -m src.evaluate --policy expectimax --depth 1 --seeds 100 --tag expectimax_d1

Write-Host "== Distilled model (if trained) =="
if (Test-Path "results\models\distill_final.pt") {
    & $py -m src.evaluate --policy distilled --model results\models\distill_final.pt --seeds 100 --tag distill_final
    & $py -m src.evaluate --policy distilled --model results\models\distill_final.pt --tta --seeds 100 --tag distill_final_tta
} else {
    Write-Host "results\models\distill_final.pt not found; run src.train_distill and src.train_final first."
}

Write-Host "== Inference cost + figures =="
& $py -m src.cost
& $py -m src.plots

Write-Host "Done. See results\eval_*.json and results\figures\."
Write-Host "Long training commands are listed in README.md (PPO and distillation sections)."
