#!/usr/bin/env bash
# Full pipeline. Run from anywhere:  bash Project-experiments/run_all.sh
# Optional: BACKBONE=google/vit-base-patch16-224-in21k bash Project-experiments/run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

BACKBONE=${BACKBONE:-edumunozsala/vit_base-224-in21k-ft-cifar100}
POOL=${POOL:-cls}
TAG=$(echo "${BACKBONE}" | sed 's#/#__#g')__${POOL}

python 00_viz_corruptions.py
python 01_cache_features.py --backbone "${BACKBONE}" --pool "${POOL}"
python 02_train_heads.py --tag "${TAG}" --seeds 0 1 2 3 4
python 03_evaluate.py --tag "${TAG}"
python 04_plot.py --tag "${TAG}"
python 05_check_hypothesis.py --tag "${TAG}"
python 06_bandpass.py --tag "${TAG}"
