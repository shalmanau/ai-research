#!/usr/bin/env bash
# Independent postprocessing of the same frozen predictions from reproduce.sh.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1
mkdir -p cache routing
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
for seed in 21713 5711 8849; do
    missing=()
    for part in train dev books wiki stories; do
        if [[ ! -f "cache/route-$part-$seed.npz" ]]; then missing+=("$part"); fi
    done
    if (( ${#missing[@]} )); then
        python -B -u route_collect.py --seed "$seed" --part "${missing[@]}" > "routing/collect-$seed.log"
    fi
done
python -B -u route_model.py > routing/checks.log
python -B -u route_fit.py --part dev > routing/fit.log
python -B -u route_audit.py --lock > routing/choice.log
python -B -u route_fit.py --part books wiki stories --restore > routing/test.log
python -B -u route_audit.py > routing/audit.log
