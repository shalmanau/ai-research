"""Summarize CW by model first and macro-average. No weighting by the most convenient layer."""
from intsafe.tables import labels,save,read,np,sha,pred,interval
from pathlib import Path
import sys
def main(*paths):
    raw=[];models=[];status=[];meta={}
    stem='cw-'
    if paths and paths[0]=='--xeon':stem='cw-xeon-';paths=paths[1:]
    for path in paths:
        d=read(path)
        key=d['task']
        if not d['complete']:raise ValueError((path,d.get('exception')))
        assert key not in meta
        meta[key]=d
        assert len(set(d['indices']))==len(d['indices'])
        valid=d['layers'];batches=d['checks']
        assert valid and len({j['node'] for j in valid})==len(valid)
        changes=sum(q['decisions'] for q in batches)
        print(key,'layers',len(valid),'inputs',len(d['indices']),'exporting activation changes',changes)
        for q in valid:
            assert q['n']==4*q['k']
            c=int(q['rows']*q['n'])
            assert q['vs_exact']+q['vs_avx2']==q['changed'] and (not q['vs_exact'] or not q['vs_avx2'])
            e=q['energies']
            r=dict(model=key,inputs=len(d['indices']),node=q['node'],k=q['k'],n=q['n'],events=q['events'],cells=c,changed=q['changed'],
                    vs_exact=q['vs_exact'],vs_avx2=q['vs_avx2'],zmin=min(q['zero_points']),zmax=max(q['zero_points']),
                    energy=e[0],residual_energy=e[1],residual_l1=e[3]/e[2] if e[2] else None,observed_affected=changes)
            status.append(r)
            for effect,modes in q['laws'].items():
                for test,v in modes.items():
                    assert v['low']<=v['order']<=v['high']
                    raw.append(dict(model=key,node=r['node'],columns=r['n'],effect=effect,rule=test,first=v['first'],
                        winner=v['truth'],value=v['value'],rank=v['order'],rank_low=v['low'],rank_high=v['high'],
                        hit=int(v['order']<=16),hit_uniform=v['chance'],fraction=v['captured'],fraction_uniform=v['fair']))
    for k in sorted(meta):
        for effect in ('rise','maximum','energy','gelu'):
            for q in sorted({r['rule'] for r in raw}):
                block=[r for r in raw if r['model']==k and r['effect']==effect and r['rule']==q]
                active=[r for r in block if r['fraction'] is not None]
                agg=dict(model=k,effect=effect,rule=q,all_layers=len(block),active=len(active))
                for field in ('hit','hit_uniform','fraction','fraction_uniform'):
                    agg[field]=np.mean([r[field] for r in active]) if active else None
                if effect=='rise' and q=='envelope':print(agg)
                models.append(agg)
    macro=[]
    for effect in ('rise','maximum','energy','gelu'):
        for q in sorted({r['rule'] for r in raw}):
            entries=[r for r in models if r['effect']==effect and r['rule']==q and r['model']!='minilm' and r['active']]
            if not entries:continue
            u=dict(effect=effect,rule=q,n_models=len(entries),
                   **{k:np.mean([r[k] for r in entries]) for k in ('hit','hit_uniform','fraction','fraction_uniform')})
            if effect=='rise':print('macro',q,'rate',u['hit'],'best',u['fraction'],'random tie',u['fraction_uniform'])
            macro.append(u)
    print('raw compared',sum(v['cells'] for v in status),'sum mismatch',sum(v['vs_avx2'] for v in status),'layers',len(status))
    save(stem+'layers',status);save(stem+'fits',raw);save(stem+'models',models)
    if macro:save(stem+'macro',macro)
if __name__=='__main__':main(*sys.argv[1:])
