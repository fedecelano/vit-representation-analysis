#!/bin/bash
#SBATCH --job-name=gqa-relation-extra
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$HOME/thesis/code/vit-representation-analysis"
source "$HOME/thesis/venvs/steervit/bin/activate"
python scripts/train_relation_extra_probes.py \
  --features-dir "$HOME/thesis/outputs/gqa_probing_5k/relation_union_visibility50" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing_5k/regions_visibility50" \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/relation_probing_extra_seed42" \
  --device cpu --threads 4 --seed 42 \
  --epochs 80 --patience 10 --batch-size 512 \
  --lr 0.001 --weight-decay 0.0001 --sampling balanced
