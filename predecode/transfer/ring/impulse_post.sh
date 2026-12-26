#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
python ring/impulse_invariance.py > "$d/invariance.log" 2>&1
python -u ring/impulse_weighted_text.py > "$d/weighted-text.log" 2>&1
python -u ring/impulse_delay.py --eval > "$d/delay-eval.log" 2>&1
python -u ring/impulse_delay_audit.py > "$d/delay-audit.log" 2>&1
