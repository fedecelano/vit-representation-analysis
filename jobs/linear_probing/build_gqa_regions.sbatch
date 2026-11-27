#!/bin/bash
#SBATCH --job-name=gqa-regions
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
SPLIT="${1:?Specify train, val, or test}"
case "$SPLIT" in train|val|test) ;; *) echo 'Invalid split' >&2; exit 2 ;; esac
source "$HOME/thesis/venvs/steervit/bin/activate"
cd "$HOME/thesis/code/vit-representation-analysis"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2
python scripts/linear_probing/build_gqa_region_features.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing/probing_5k" \
  --dense-dir "$HOME/thesis/outputs/gqa_probing/features_extracted/$SPLIT" \
  --output-dir "$HOME/thesis/outputs/gqa_probing/region_features/$SPLIT" \
  --split "$SPLIT" \
  --min-visibility 0.5
