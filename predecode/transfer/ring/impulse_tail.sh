#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
python -u ring/impulse_tail.py > "$d/tail.log" 2>&1
python -u ring/impulse_tail_audit.py > "$d/tail-audit.log" 2>&1
