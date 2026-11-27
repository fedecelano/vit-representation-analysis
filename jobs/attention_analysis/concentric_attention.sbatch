#!/bin/bash
#SBATCH --job-name=gqa-attn-context
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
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

MAX_IMAGES="${1:-0}"

OUTPUT_DIR="$HOME/thesis/outputs/gqa_probing/concentric_attention_analysis"

if [[ "$MAX_IMAGES" -gt 0 ]]; then
    OUTPUT_DIR="${OUTPUT_DIR}_debug_${MAX_IMAGES}"
fi

echo "=== JOB START ==="
date
hostname
echo "Python: $(which python)"
python --version

echo "=== GPU ==="
nvidia-smi

echo "=== EXPERIMENT CONFIGURATION ==="
echo "Max images: $MAX_IMAGES"
echo "Output directory: $OUTPUT_DIR"
echo "Ring radii (patches): 1 3 6"

echo "=== START CONCENTRIC ATTENTION ANALYSIS ==="

python -u scripts/attention_analysis/concentric_attention_analysis.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing/probing_5k" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing/region_features/test" \
  --output-dir "$OUTPUT_DIR" \
  --checkpoint steervit_dinov2_base.pth \
  --split test \
  --device cuda:0 \
  --max-images "$MAX_IMAGES" \
  --radii 1 3 6 \
  --bootstrap 500 \
  --seed 42

echo "=== JOB COMPLETED ==="
date
