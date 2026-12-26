"""Recompute the signed pilot and stopping decision from anonymized row-level results."""
from collections import defaultdict
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np

def verify(raw,model,key,name,store):
    rows=[r for r in raw if r['model']==model and r['source']==key]
    assert len({(r['document'],r['box'],r['method']) for r in rows})==len(rows)
    columns=defaultdict(dict)
    for r in rows:
        columns[(r['document'],r['box'])][r['method']]=int(r['digits_correct'])
    assert len({f[0] for f in columns})==64 and len(columns)==128
    docs=defaultdict(list)
    for (doc,box),c in columns.items():
        avg=(c['plus1']+c['minus1'])/2
        recurrence=(c['plus2']+c['minus2'])/2
        s=1 if model=='q3' else -1
        docs[doc].append([c['zero'],avg,recurrence,s*(c['zero']-avg),s*(recurrence-avg)])
    aa=np.array([np.mean(docs[d],axis=0) for d in sorted(docs)])
    rng=np.random.default_rng(180763)
    mu=aa.mean(0)
    boot=aa[rng.integers(len(aa),size=(2000,len(aa)))].mean(1)
    ci=np.quantile(boot,[.025,.975],axis=0)
    saved=store['summaries'][key+'/'+model]['inside_minus_split']
    assert np.isclose(mu[3],saved['diff']) and np.isclose(mu[3],store['chosen'][model])
    print(name,'zero, ±p, ±2p (%):',np.round(mu[:3]*100,3).tolist(),
        'signed Δ and receipt CI (pp):',round(mu[3]*100,3),np.round(ci[:,3]*100,3).tolist(),
        'recurrence Δ (pp):',round(mu[4]*100,3))
    return float(mu[3]),set(docs)

def main(path):
    meta=json.loads((path/'grid_result.json').read_text())
    raw=list(csv.DictReader((path/'grid_audit.csv').open()))
    source=Path(__file__).with_name('visiongrid.py')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['script_sha256']
    assert not {'transcript','image','label','prediction','answer'}&set(raw[0])
    if meta['status'] in {'failed','partial_external_failure'} or meta['status'].startswith('budget_stop_'):
        print('Incomplete job, stage:',meta['status'],meta.get('failure'))
        if 'chosen' not in meta:return
    key=meta['chosen']['stage']
    a,ad=verify(raw,'q3',key,'Qwen3',meta)
    b,bd=verify(raw,'q25',key,'Qwen2.5',meta)
    assert ad==bd
    go=(a>=.05 and b>0)
    assert go==meta['chosen']['go']
    if not go:
        assert all(r['source'].startswith('pilot') for r in raw)
        assert not any(k in meta['audit'] for k in ('test_0','jp'))
    print('GO' if go else 'NO-GO', 'status',meta['status'])
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
