#!/bin/bash
#SBATCH --job-name=gqa-feature-extraction
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "$HOME/thesis/venvs/steervit/bin/activate"

export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$HOME/thesis/code/vit-representation-analysis"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

python scripts/extract_visual_dataset.py \
    --manifest manifests/gqa_clean_images.jsonl \
    --output-dir "$HOME/thesis/outputs/visual_features_gqa_clean" \
    --batch-size 2 \
    --shard-size 16 \
    --workers 2
