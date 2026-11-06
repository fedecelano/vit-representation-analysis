#!/bin/bash
#SBATCH --job-name=gqa-attn-steering
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:lovelace:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$HOME/thesis/code/vit-representation-analysis"
source "$HOME/thesis/venvs/steervit/bin/activate"
export LD_LIBRARY_PATH="/deepstore/software/python/3.10.7/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== JOB START ==="
date
hostname
echo "Python: $(which python)"
python --version

echo "=== GPU ==="
nvidia-smi

echo "=== START ATTENTION ANALYSIS ==="

python -u scripts/analyze_attention_for_steering.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing_5k/regions_visibility50/test" \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/attention_for_steering_test" \
  --checkpoint steervit_dinov2_base.pth \
  --split test \
  --max-images "${1:-0}" \
  --bootstrap 500 \
  --seed 42
