#!/usr/bin/env bash
# Run in a fresh copy. The AD checkpoints and local TinyStories shard must already be present.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1
mkdir -p cache pilot development mass-dev dict-dev confirmation reserve phrase trie segments
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
python -B -u prepare.py > cache/prepare.log
python -B -u balance.py
python -B -u guards.py
python -B -u verify_data.py
python -B -u books.py > cache/books.log
python -B -u recode.py > cache/recode.log
python -B -u checks.py > checks.log
python -B -u pilot_fit.py > pilot/fit.log
python -B -u measure.py > pilot/eval.log
python -B -u develop.py > development/run.log
python -B -u codebook.py > dict-dev/screen.log
python -B -u dict_dev.py > dict-dev/controls.log
python -B -u white.py > dict-dev/white.log
python -B -u calibrate.py > mass-dev/recheck.log
python -B -u launch.py > confirmation/full.log
python -B -u confirm.py --run original,rare,common,common_random > confirmation/books.log
python -B -u audit.py > confirmation/audit.log
python -B -u additional_audit.py > confirmation/prices.log
python -B -u book_audit.py > confirmation/book-paired.log
python -B -u reserve.py > reserve/pilot.log
python -B -u reserve_train.py > reserve/train-pilot.log
python -B -u reserve_prepare.py > reserve/prepare.log
python -B -u event.py > reserve/event.log
python -B -u phrase_math.py > phrase/math.log
python -B -u phrase_data.py > phrase/material.log
python -B -u phrase_features.py --seed 21713 --part develop > phrase/develop.log
python -B -u phrase_eval.py > phrase/pilot.log
python -B -u event_confirm.py > reserve/confirm.log
python -B -u event_audit.py > reserve/audit.log
python -B -u phrase_features.py --part books wikipedia > phrase/collect.log
python -B -u phrase_confirm.py > phrase/confirm.log
python -B -u dense_verify.py > dense.log
python -B -u trie_checks.py > trie/checks.log
python -B -u trie_fit_data.py > trie/collect.log
python -B -u trie_train.py > trie/fit.log
python -B -u trie_extra.py > trie/extra.log
python -B -u segment_data.py > segments/material.log
python -B -u segment_overlap.py > segments/overlap.log
python -B -u ngram.py --timing > segments/ngram-check.log
python -B -u segment_checks.py > segments/checks.log
python -B -u segment_fit.py --seed 21713 --part dev > segments/dev-first.log
python -B -u segment_fit.py --seed 5711 8849 --part dev > segments/dev.log
python -B -u segment_audit.py --lock > segments/choice.log
python -B -u segment_fit.py --seed 21713 5711 8849 --part books wiki stories > segments/test.log
python -B -u segment_audit.py > segments/audit.log
python -B -u streaming_check.py > segments/stream.log
python -B -u score_text.py --check > segments/local-check.json
printf '%s\n' 'Jane looked at the map. A moment later Jane folded it.' | python -B score_text.py --details > segments/local-example.json
