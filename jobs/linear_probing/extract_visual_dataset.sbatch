#!/bin/bash
#SBATCH --job-name=gqa-dense-features
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
module load python/3.10.7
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
OUTPUT="$HOME/thesis/outputs/gqa_probing/features_extracted/$SPLIT"
if [[ -n "$LIMIT" ]]; then
  EXTRA=(--limit "$LIMIT")
  OUTPUT="$HOME/thesis/outputs/gqa_probing_test/${SPLIT}_${LIMIT}"
fi
python scripts/linear_probing/extract_visual_dataset.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing/probing_5k" \
  --split "$SPLIT" \
  --output-dir "$OUTPUT" \
  --checkpoint steervit_dinov2_base.pth \
  --batch-size 8 \
  --shard-size 16 \
  --workers 4 \
  --profile \
  "${EXTRA[@]}"
validation_start=$SECONDS
python scripts/linear_probing/validate_visual_dataset.py --output-dir "$OUTPUT" --verify-values
echo "TIMING validation_s=$((SECONDS - validation_start))"
