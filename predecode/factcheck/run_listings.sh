#!/usr/bin/env bash
# Independent Data2txt study. CPU, one thread.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
sha256sum --check listing_plan.sha256
python get_data.py
python listing_checks.py -v
if [[ ! -f cache/listing_tiny.jsonl.gz ]]; then
    python listing_input.py
fi
python listing_study.py validate
python listing_study.py test
python listing_audit.py
python listing_demo.py
