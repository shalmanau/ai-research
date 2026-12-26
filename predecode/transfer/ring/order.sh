#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/ring cache/ring
python -u ring/ngrams.py dev 173
python -u ring/jobs.py --models binary four ring plain dual mlm ar shift endpoint
python -u ring/jobs.py --models lstm twin pyramid local reversed mixed mlmrel dualrel mlm40
