#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
for m in muon lee lee4; do
    python -u ring/impulse_eval.py "$m" > "$d/$m/eval.log" 2>&1
done
python -u ring/impulse_audit.py > "$d/audit.log" 2>&1
python -u ring/impulse_once.py > "$d/once.log" 2>&1
python -u ring/impulse_identity_test.py > "$d/alias-identity.log" 2>&1
python -u ring/impulse_small.py > "$d/small.log" 2>&1
python -u ring/impulse_once_text.py > "$d/once-text.log" 2>&1
python -u ring/impulse_once_audit.py > "$d/once-audit.log" 2>&1
python -u ring/impulse_equivalence.py --eval > "$d/alias-values.log" 2>&1
python -u ring/impulse_equiv_audit.py --singles > "$d/alias-audit-part.log" 2>&1
python -u ring/impulse_equiv_text.py > "$d/alias-text.log" 2>&1
python -u ring/impulse_equiv_audit.py > "$d/alias-audit.log" 2>&1
python -u ring/impulse_plot.py > "$d/plot.log" 2>&1
