#!/bin/bash
#SBATCH --job-name=gqa-attention
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "$HOME/thesis/venvs/steervit/bin/activate"
export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$HOME/thesis/code/vit-representation-analysis"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python scripts/analyze_dinov2_attention.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --split test \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/attention_qualitative_test_seed42" \
  --checkpoint steervit_dinov2_base.pth \
  --max-images "${1:-6}" \
  --blocks 1,4,7,9,12 \
  --head-block 12
