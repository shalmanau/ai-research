#!/usr/bin/env bash
# Execute from any directory. Source data are read only from public pinned corpora.
set -euo pipefail
cd "$(dirname "$0")"/..
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/ring cache/ring
python ring/separation_check.py
python ring/adjacent_check.py
python ring/attention_check.py
python ring/shared_attention_check.py
case "${1:-primary}" in
  primary)
    python ring/data.py 64
    bash ring/order.sh
    python ring/evaluate.py --files binary_173_1000 four_173_1000 lstm_173_1000 twin_173_1000 \
       shift_173_1000 ring_173_1000 plain_173_1000 dual_173_1000 dual_173_500 ar_173_1000 \
       endpoint_173_1000 pyramid_173_1000 local_173_1000 reversed_173_1000 mixed_173_1000 \
       dualrel_173_1000 dualrel_173_500
    python ring/evaluate.py --files binary_173_1000 lstm_173_1000 mlm_173_1000 mlmrel_173_1000 mlm40_173_1000 --limit 320
    python ring/ngrams.py test 173
    python ring/compact.py 2-1 2-2
    python ring/intervene.py binary_173_1000 lstm_173_1000
    python ring/summary.py
    python ring/summary.py --split test_320
    ;;
  crossover)
    python ring/data.py 65
    python ring/crossover.py 173 821 1901
    python ring/matched.py 173 821 1901
    ;;
  tables)
    python ring/summary.py
    python ring/summary.py --split test_320
    python ring/intervene.py
    python ring/crossover.py
    python ring/matched.py
    ;;
  scale)
    python ring/scale.py
    ;;
  loop)
    python ring/loop.py
    ;;
  phase)
    python ring/phase.py
    ;;
  compression)
    source_dir="${2:-results/ring/loop}"
    python ring/fold.py "$source_dir"
    python ring/fold_audit.py
    python ring/offset.py "$source_dir"
    python ring/offset_audit.py
    python ring/offset_plot.py
    python ring/deploy_check.py "$source_dir"
    python ring/commute.py "$source_dir"
    python ring/precision.py
    ;;
  *)
    echo "Expected primary, crossover, tables, scale, loop, phase or compression" >&2
    exit 2
    ;;
esac
