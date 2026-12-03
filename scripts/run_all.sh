#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:-./datasets}
SEED=${2:-0}

for config in \
  configs/citeseer.yaml \
  configs/cora.yaml \
  configs/flickr.yaml \
  configs/blogcatalog.yaml \
  configs/classic4.yaml \
  configs/reviews.yaml; do
  python main.py --config "$config" --data-root "$DATA_ROOT" --seed "$SEED"
done
