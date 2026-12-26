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
python -u ring/impulse_equivalence.py --freeze > "$d/alias-search.log" 2>&1
python -u ring/impulse_cli.py ../cache/native/LoopLM-Llama3Arch-2x10-Muon/model.safetensors --check > "$d/standalone.json"
python -u ring/impulse_weighted.py > "$d/weighted.log" 2>&1
python -u ring/impulse_delay.py --freeze > "$d/delay.log" 2>&1
bash ring/impulse_resume.sh
python -u ring/impulse_leak.py > "$d/leakage.log" 2>&1
python -u ring/impulse_geometry.py > "$d/alias-geometry.log" 2>&1
bash ring/impulse_post.sh
python -u ring/impulse_equiv_plot.py
bash ring/impulse_signed.sh
python -u ring/impulse_frontier.py
python -u ring/impulse_signed_plot.py
bash ring/impulse_tail.sh
