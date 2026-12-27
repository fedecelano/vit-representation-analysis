#!/bin/bash
#SBATCH --job-name=gqa-attn-size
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
export LD_LIBRARY_PATH="$HOME/thesis/libs:/deepstore/software/python/3.10.7/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HOME="$HOME/thesis/models/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
MAX_IMAGES="${1:-0}"
SCHEME="${2:-adaptive}"
OUTPUT_DIR="$HOME/thesis/outputs/gqa_probing/concentric_attention_by_size"
case "$SCHEME" in
    adaptive) RADII=(--small-radii 1 2 4 --medium-radii 1 3 6 --large-radii 2 4 8) ;;
    fixed) RADII=(--fixed-radii 1 3 6); OUTPUT_DIR="${OUTPUT_DIR}_fixed" ;;
    *) echo "Scheme must be adaptive or fixed" >&2; exit 2 ;;
esac
if [[ "$MAX_IMAGES" -gt 0 ]]; then OUTPUT_DIR="${OUTPUT_DIR}_debug_${MAX_IMAGES}"; fi
echo "=== JOB START ==="
date
hostname
python --version
nvidia-smi
echo "Scheme: $SCHEME | Output: $OUTPUT_DIR | Max images: $MAX_IMAGES"
echo "=== ENVIRONMENT DIAGNOSTICS ==="
echo "=== CHECK LIBFFI ==="
ls -lh "$HOME/thesis/libs/libffi.so.7"

ldd /deepstore/software/python/3.10.7/lib/python3.10/lib-dynload/_ctypes.cpython-310-x86_64-linux-gnu.so

echo "=== CHECK CTYPES ==="
python -c "import ctypes; print('ctypes OK')"

echo "=== CHECK PYTORCH ==="
python -c "import torch; print('PyTorch OK:', torch.__version__)"

echo "=== CHECK CUDA ==="
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

python -u scripts/attention_analysis/concentric_attention_by_size.py \
  --dataset-dir "$HOME/thesis/data/gqa_probing/probing_5k" \
  --regions-dir "$HOME/thesis/outputs/gqa_probing/region_features/test" \
  --output-dir "$OUTPUT_DIR" \
  --checkpoint steervit_dinov2_base.pth \
  --split test \
  --device cuda:0 \
  --max-images "$MAX_IMAGES" \
  "${RADII[@]}" \
  --bootstrap 500 \
  --seed 42
echo "=== JOB COMPLETED ==="
date
