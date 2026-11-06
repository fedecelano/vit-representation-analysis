#!/bin/bash
#SBATCH --job-name=gqa-attn-quant
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "$HOME/thesis/venvs/steervit/bin/activate"
export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$HOME/thesis/code/vit-representation-analysis"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python scripts/analyze_dinov2_attention_quantitative.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing_5k/regions_visibility50/test" \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/attention_quantitative_test" \
  --checkpoint steervit_dinov2_base.pth \
  --split test \
  --max-images "${1:-60}" \
  --max-objects-per-image 12 \
  --max-relations-per-label-image 5
