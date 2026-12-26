#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
d=results/ring/impulse
model=../cache/native/LoopLM-Llama3Arch-2x10-Muon/model.safetensors
python -u ring/impulse_cli.py "$model" --check > "$d/standalone-repeat.json"
python -u ring/impulse_cli.py "$model" --outward --depth 8 --check > "$d/standalone-signed.json"
for k in 7 9;do
    python -u ring/impulse_cli.py "$model" --outward --depth "$k" --check > "$d/standalone-signed-$k.json"
done
python - <<'PY'
from pathlib import Path
import json
d=Path('results/ring/impulse')
def read(z):return json.loads((d/z).read_text())
ref=read('standalone.json')
out=read('standalone-repeat.json')
assert all(ref[k]==out[k] for k in ref if k!='prediction_seconds')
data=read('signed/muon/choices.json')
for k in (7,8,9):
    run=read('standalone-signed.json' if k==8 else f'standalone-signed-{k}.json')
    item=data['data'][str(k)]['cases']['outward']
    assert run['new_depth']==k and run['rollback_verified'] and run['rule']=='outward'
    assert run['ids']==data['ids']
    assert all(item[key]==run[key] for key in ('row','col','before','after'))
    print(k,{key:run[key] for key in ('row','col','before','after','prediction_seconds')})
PY
