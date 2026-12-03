#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-configs/cora.yaml}
DATA_ROOT=${2:-./datasets}
SEED=${3:-0}

python main.py --config "$CONFIG" --data-root "$DATA_ROOT" --seed "$SEED"
