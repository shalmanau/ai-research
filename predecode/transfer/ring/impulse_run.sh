#!/bin/bash
# Run from /workspace/bridge/transfer after fetching the pinned public model artifacts.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
mkdir -p "$d"
if [[ "${1:-}" != "--from-choices" ]]; then
    python -u ring/impulse_pick.py > "$d/search.log" 2>&1
fi
records=("$d"/*/71104{3,4,5}/choice.json)
[[ ${#records[@]} == 9 ]]
sha256sum "${records[@]}" > "$d/choices.sha256"
for m in muon lee lee4; do
    python -u ring/impulse_eval.py "$m" > "$d/$m/eval.log" 2>&1
done
