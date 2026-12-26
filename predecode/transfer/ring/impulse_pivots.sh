#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
if [[ "${1:-}" != "--from-choices" ]]; then
    python -u ring/impulse_pivots.py --freeze > "$d/pivots-freeze.log" 2>&1
    python -u ring/impulse_pivots.py --single > "$d/pivots-single.log" 2>&1
fi
python -u ring/impulse_pivots_audit.py --singles > "$d/pivots-single-audit.log" 2>&1
python -u ring/impulse_pivots.py --text > "$d/pivots-text.log" 2>&1
python -u ring/impulse_pivots_audit.py > "$d/pivots-audit.log" 2>&1
