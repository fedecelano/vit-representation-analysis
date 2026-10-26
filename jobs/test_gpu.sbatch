#!/bin/bash
#SBATCH --job-name=vit-gpu-test
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "$HOME/thesis/venvs/steervit/bin/activate"

echo "=== SLURM ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

echo "=== GPU ==="
nvidia-smi

echo "=== PYTORCH ==="
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), "CUDA not available"

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(device))

properties = torch.cuda.get_device_properties(device)
print("GPU memory (GiB):", round(properties.total_memory / 1024**3, 2))

x = torch.randn(1024, 1024, device=device)
y = x @ x

torch.cuda.synchronize()
print("Matrix multiplication:", y.shape)
print("GPU test passed!")
PY
