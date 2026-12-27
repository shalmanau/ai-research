#!/usr/bin/env bash
# Full CPU reproduction. Run in a separate copy to preserve the published outputs.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
sha256sum --check plan.sha256
python get_data.py
if [[ ! -f cache/prepared ]]; then
    python corpus.py
fi
python extract.py nli fit:4 dev:4 fit:100 dev:80
python checks.py -v
python experiment.py pilot
python experiment.py freeze
python extract.py lex fit ragtest franktest
python pack_stats.py
python extract.py nli ragtest franktest
python extract.py tiny ragtest franktest
python experiment.py final
python audit.py
python audit.py --decompose > mechanism.csv
python value.py > value.csv
python dashboard.py
if [[ ! -f example.html ]]; then
    python review.py examples.jsonl --budget 4 --policy one --html example.html
fi
