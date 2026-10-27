#!/bin/bash
#SBATCH --job-name=gqa-relation-union
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
SPLIT="${1:?Usage: sbatch jobs/build_gqa_relation_union.sbatch train|val|test}"
case "$SPLIT" in train|val|test) ;; *) exit 2 ;; esac
cd "$HOME/thesis/code/vit-representation-analysis"
source "$HOME/thesis/venvs/steervit/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2
python scripts/build_gqa_relation_union_features.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --dense-dir "$HOME/thesis/outputs/gqa_probing_5k/dinov2_base_no_steering/$SPLIT" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing_5k/regions_visibility50/$SPLIT" \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/relation_union_visibility50/$SPLIT" \
  --split "$SPLIT" --min-visibility 0.5
