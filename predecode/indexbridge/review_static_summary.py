"""Summarize CW independently, by model with no pooling of dependent layers."""
from pathlib import Path
import math,csv,json,itertools
def avg(v):return sum(v)/len(v) if v else None
def work():
    raw={x['model']:x for x in (json.loads(f.read_text()) for f in Path('.').glob('review_static_*.json')) if 'model' in x}
    assert sorted(raw)==sorted(('minilm','rte_deberta','qnli_electra','mrpc_roberta','sst_distilbert'))
    records=[];scores=[];macros=[];contrasts=[]
    for model,d in raw.items():
        for test in d['tests']:
            for n in test['nodes']:
                for rule,x in n['stats'].items():
                    rank,cover,fair,p,first=x
                    r=dict(model=model,split=test['split'],node=n['node'],truth=n['truth'],peak=n['peak'],rule=rule,
                           rank=rank,hit=int(rank<=16) if rank else None,coverage=cover,fair=fair,
                           fair_hit=p,first=int(rank==1) if rank else None)
                    records.append(r)
    metrics=['coverage','hit','fair','fair_hit','first']
    for split in (0,1):
        for rule in sorted({r['rule'] for r in records}):
            for model in sorted(raw):
                rows=[r for r in records if r['rule']==rule and r['split']==split and r['model']==model]
                active=[r for r in rows if r['peak']>0]
                out=dict(model=model,split=split,rule=rule,layers=len(rows),active=len(active))
                out.update({k:avg([x[k] for x in active]) for k in metrics})
                scores.append(out)
            valid=[r for r in scores if r['rule']==rule and r['split']==split and r['model']!='minilm' and r['active']]
            out=dict(split=split,rule=rule,models=len(valid),active=sum(r['active'] for r in valid))
            out.update({k:avg([x[k] for x in valid]) for k in metrics});macros.append(out)
        for rule in sorted({r['rule'] for r in records if r['rule']!='envelope'}):
            diffs=[]
            for model in sorted(raw):
                m=[r for r in scores if r['model']==model and model!='minilm' and r['split']==split and r['active']]
                if not m:continue
                q={r['rule']:r for r in m}
                diffs.append(q['envelope']['coverage']-q[rule]['coverage'])
            pos=sum(x>1e-12 for x in diffs);neg=sum(x< -1e-12 for x in diffs);n=pos+neg
            if len(diffs)>=2:
                drop=[avg(diffs[:i]+diffs[i+1:]) for i in range(len(diffs))]
                contrasts.append(dict(split=split,control=rule,delta=avg(diffs),better=pos,worse=neg,
                                 ties=len(diffs)-n,leave_one_min=min(drop),leave_one_max=max(drop),
                                 one_sided_sign=sum(math.comb(n,r) for r in range(pos,n+1))/2**n))
    for name,rows in [('models',scores),('macro',macros),('contrast',contrasts)]:
        path=Path('review_rank_'+name+'.csv')
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for split in (0,1):
        for r in sorted([a for a in macros if a['split']==split],key=lambda t:-t['coverage']):
            print(split,r['models'],r['active'],r['rule'],*(round(r[k],4) for k in metrics))
        for r in [x for x in scores if x['rule']=='envelope' and x['split']==split]:
            print('by model',r['model'],r['active'],r['layers'],round(r['coverage'] or 0,4))
if __name__=='__main__':work()
