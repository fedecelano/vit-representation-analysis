#!/bin/bash
#SBATCH --job-name=gqa-attribute-probes
#SBATCH --account=dmb
#SBATCH --partition=dmb
#SBATCH --qos=research
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$HOME/thesis/code/vit-representation-analysis"
source "$HOME/thesis/venvs/steervit/bin/activate"
python scripts/train_attribute_probes.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing_5k" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing_5k/regions_visibility50" \
  --mapping-file config/attribute_mapping_macro_5.json \
  --output-dir "$HOME/thesis/outputs/gqa_probing_5k/attribute_probing_baseline_seed42" \
  --device cpu --threads 4 --epochs 80 --patience 10 \
  --batch-size 512 --lr 0.001 --weight-decay 0.0001 --seed 42
