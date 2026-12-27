#!/usr/bin/env bash
# Requires the already trained English models from reproduce.sh.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1
mkdir -p cache segments
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
python -B -u parallel_material.py > segments/parallel-material.log
python -B -u segment_fit.py --seed 21713 5711 8849 --part parallel-english parallel-german parallel-french parallel-italian > segments/parallel-test.log
python -B -u parallel_review.py > segments/parallel-audit.log
