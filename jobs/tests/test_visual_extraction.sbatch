#!/bin/bash
#SBATCH --job-name=vit-feature-test
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Activate environment
source "$HOME/thesis/venvs/steervit/bin/activate"

# Hugging Face cache
export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Project directory
cd "$HOME/thesis/code/vit-representation-analysis"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

echo "=== ENVIRONMENT ==="
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "Hugging Face cache: $HF_HOME"

echo "=== FEATURE EXTRACTION ==="
python scripts/tests/test_visual_extraction.py \
    --checkpoint steervit_dinov2_base.pth \
    --image "$HOME/thesis/data/gqa_probing/images/train/19.jpg"
