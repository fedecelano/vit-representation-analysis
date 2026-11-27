#!/bin/bash
#SBATCH --job-name=gqa-relation-union
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --cpus-per-task=8
#SBATCH --mem=14G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
SPLIT="${1:?Usage: sbatch jobs/build_gqa_relation_union.sbatch train|val|test}"
case "$SPLIT" in train|val|test) ;; *) exit 2 ;; esac
module load python/3.10.7
cd "$HOME/thesis/code/vit-representation-analysis"
source "$HOME/thesis/venvs/steervit/bin/activate"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
python scripts/linear_probing/build_gqa_relation_union_features.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing/probing_5k" \
  --dense-dir "$HOME/thesis/outputs/gqa_probing/features_extracted/$SPLIT" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing/region_features/$SPLIT" \
  --output-dir "$HOME/thesis/outputs/gqa_probing/relation_union_features/$SPLIT" \
  --split "$SPLIT" --min-visibility 0.5
