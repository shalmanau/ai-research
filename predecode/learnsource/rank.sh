#!/usr/bin/env bash
# Requires the prior lexical proposals and the raw-material cache in this directory.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1
mkdir -p cache trie/rank
export TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
python -B -u rank_loss.py > trie/rank/fit.log
python -B -u rank_audit.py --partial > trie/rank/initial.log
python -B -u rank_books.py --index > trie/rank/index.log
python -B -u rank_books.py > trie/rank/collect.log
python -B -u rank_loss.py --external > trie/rank/test.log
python -B -u rank_audit.py > trie/rank/audit.log
