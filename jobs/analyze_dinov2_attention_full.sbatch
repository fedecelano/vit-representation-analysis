#!/bin/bash
#SBATCH --job-name=gqa-attn-full
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source "$HOME/thesis/venvs/steervit/bin/activate"
export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$HOME/thesis/code/vit-representation-analysis"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python scripts/analyze_dinov2_attention_full.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing_5k/regions_visibility50/test" \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/attention_full_test${1:+_pilot}" \
  --attribute-map config/attribute_mapping_macro_5.json \
  --attribute-audit "$HOME/thesis/outputs/gqa_probing_5k/attribute_probing_baseline_seed42/class_selection_audit.json" \
  --checkpoint steervit_dinov2_base.pth \
  --split test \
  --max-images "${1:-0}" \
  --bootstrap 1000 --seed 42
