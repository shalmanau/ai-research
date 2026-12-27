#!/usr/bin/env bash
# Requires route.sh and its matching cached traces. Both English transfer panels are complete.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1
mkdir -p cache speed
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
python -B -u speed_material.py --headers > speed/headers.log
python -B -u speed_material.py > speed/material.log
python -B -u speed_core.py --prepare --part dev > speed/fit.log
python -B -u speed_audit.py --lock > speed/choice.log
python -B -u speed_core.py --part books wiki stories > speed/old.log
python -B -u speed_core.py --part speed-prose speed-wiki > speed/test.log
if [[ "${1:-}" = "--translations" ]]; then
    python -B -u speed_core.py --part parallel-english parallel-german parallel-french parallel-italian > speed/transfer.log
fi
python -B -u speed_audit.py > speed/audit.log
python -B -u count_table.py > speed/rebuild.log
python -B -u score_mix.py --check --check-part speed-prose > speed/live.json
python -B -u score_mix.py --check --check-part speed-wiki > speed/live-wiki.json
printf '%s\n' 'Jane looked at the map. A moment later Jane folded it.' | python -B score_mix.py --details > speed/example.json
