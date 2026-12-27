#!/usr/bin/env bash
# Rebuild aggregate tables from local paired predictions, without reading raw datasets or model weights.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1
mkdir -p cache
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
python -B -u audit.py
python -B -u additional_audit.py
python -B -u book_audit.py
python -B -u event_audit.py
python -B -u phrase_confirm.py --audit-only
python -B -u trie_train.py --audit-only
python -B -u trie_extra.py --audit-only
if [[ -f trie/rank/independent-8849.npz ]]; then
    python -B -u rank_audit.py
elif [[ -f trie/rank/summary.csv ]]; then
    python -B -u rank_audit.py --partial
fi
python -B -u segment_audit.py
if [[ -f segments/parallel-summary.csv ]]; then python -B -u parallel_review.py; fi
if [[ -f routing/summary.csv ]]; then python -B -u route_audit.py; fi
if [[ -f speed/summary.csv ]]; then python -B -u speed_audit.py; fi
if [[ -f segments/length.csv ]]; then python -B -u length_extra.py --audit-only; fi

python -B -u verify_results.py
