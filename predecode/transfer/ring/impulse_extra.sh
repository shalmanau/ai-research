#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
python -u ring/impulse_identity_test.py > "$d/alias-identity.log" 2>&1
python -u ring/impulse_small.py > "$d/small.log" 2>&1
python -u ring/impulse_once_text.py > "$d/once-text.log" 2>&1
python -u ring/impulse_once_audit.py > "$d/once-audit.log" 2>&1
