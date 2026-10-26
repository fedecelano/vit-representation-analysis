#!/bin/bash
#SBATCH --job-name=gqa-dense-features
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
SPLIT="${1:-train}"
LIMIT="${2:-}"
if [[ "$SPLIT" != train && "$SPLIT" != val && "$SPLIT" != test ]]; then
  echo "Invalid split: $SPLIT" >&2; exit 2
fi
EXTRA=()
OUTPUT="$HOME/thesis/outputs/gqa_probing_5k/dinov2_base_no_steering/$SPLIT"
if [[ -n "$LIMIT" ]]; then
  EXTRA=(--limit "$LIMIT")
  OUTPUT="$HOME/thesis/outputs/gqa_probing_5k_test/${SPLIT}_${LIMIT}"
fi
python scripts/extract_visual_dataset.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --split "$SPLIT" \
  --output-dir "$OUTPUT" \
  --checkpoint steervit_dinov2_base.pth \
  --batch-size 4 \
  --shard-size 16 \
  --workers 2 \
  --profile \
  "${EXTRA[@]}"
validation_start=$SECONDS
python scripts/validate_visual_dataset.py --output-dir "$OUTPUT" --verify-values
echo "TIMING validation_s=$((SECONDS - validation_start))"
