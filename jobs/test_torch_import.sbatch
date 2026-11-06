#!/bin/bash
#SBATCH --job-name=test-torch
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --exclude=ctit085
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/test-torch_%j.out
#SBATCH --error=logs/test-torch_%j.err

source "$HOME/thesis/venvs/steervit/bin/activate"

export LD_LIBRARY_PATH="/deepstore/software/python/3.10.7/lib:${LD_LIBRARY_PATH:-}"

echo "NODE: $(hostname)"
date

python -u - <<'PY'
import time

start = time.monotonic()

print("Importing torch...", flush=True)
import torch

print("Torch:", torch.__version__, flush=True)
print("Import time:", time.monotonic() - start, flush=True)
print("CUDA available:", torch.cuda.is_available(), flush=True)
PY