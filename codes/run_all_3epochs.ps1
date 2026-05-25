# Run all Project-1 experiments with progress bars (overall + per-epoch + per-batch).
# Usage: cd codes; powershell -ExecutionPolicy Bypass -File run_all_3epochs.ps1

$ErrorActionPreference = "Stop"
python -u run_all_experiments.py
