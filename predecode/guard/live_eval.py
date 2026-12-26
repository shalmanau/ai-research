"""Paired stratified inference for both one-chain (BY) and trie (CD) direct experiments."""
from pathlib import Path
import numpy as np,json,csv,sys
def array(rec,key):
    return np.array([a[key] for a in rec],float)
def aggregate(path,b=20000):
    record=json.loads(Path(path).read_text());m=record['meta'];r=record['rows']
    assert len(set(q['code'] for q in r))==len(r)
    grp=sorted(set(q['task'] for q in r))
    masks=[np.array([i for i,q in enumerate(r) if q['task']==s]) for s in grp]
    assert len(grp)==4 and len(set(map(len,masks)))==1
    modes=m['policies']
    def ordered(q):
        w={k['mode']:k for k in q['data']}
        assert set(w)==set(modes)
        return w
    x=[ordered(q) for q in r]
    ia={mode:[q[mode] for q in x] for mode in modes}
    p=array(r,'prompt_s')
    rng=np.random.default_rng(312167)
    sampled=np.concatenate([rng.choice(j,size=(b,len(j))) for j in masks],axis=-1)
    def summary(alts):
        rows=[];points={}
        for mode,qs in alt_values.items():
            this=points[mode]={}
            for k,v in qs.items():
                this[k]=(v.sum(),v[sampled].sum(1))
        for mode in modes:
            for ref in alts:
                for k in ('calls','seconds','full','positions'):
                    a,ad=points[mode][k];base,bs=points[ref][k]
                    lo,hi=np.percentile(100*(1-ad/bs),[2.5,97.5])
                    u,v=alt_values[mode][k],alt_values[ref][k]
                    rows.append(dict(mode=mode,ref=ref,measure=k,n=len(r),value=a,base=base,
                        ratio=base/a,saved_pct=100*(1-a/base),lo=lo,hi=hi,
                        wins=int((u<v).sum()),losses=int((u>v).sum()),
                        mean_task_PCT=np.mean([100*(1-u[j].sum()/v[j].sum()) for j in masks])))
        return rows
    alt_values={};out=[]
    print(Path(path).name,'N',len(r),'complete',record['complete'],'table',round(m['table_setup_s'],2),'prefill',round(p.sum(),2),flush=True)
    for mode,xs in ia.items():
        v={k:array(xs,k) for k in ('calls','seconds','positions','tokens','nodes','overhead')}
        v['full']=v['seconds']+p
        alt_values[mode]=v
        info=dict(mode=mode,n=len(r),**{k:a.sum() for k,a in v.items()},
                  tps=v['tokens'].sum()/v['seconds'].sum(),with_prompt=v['tokens'].sum()/v['full'].sum(),
                  seconds_per_request_cold=(m['table_setup_s']+v['full'].sum())/len(r) if mode in ('bank','fused','safe','reinvest','always','always8','closed','pair','plain','raw','ranked') else v['full'].mean(),
                  disagrees=sum(a['sha']!=z['sha'] for a,z in zip(xs,ia['single'])),
                  worst_prefix=max(a.get('worst_prefix',0) for a in xs),
                  forced=sum(a.get('forced',0) for a in xs),
                  has_extra=sum(a.get('extra',0)>0 for a in xs),
                  extra=sum(a.get('extra',0) for a in xs),
                  peak=max(a.get('max_nodes',0) for a in xs),
                  paths_extra=sum(a.get('paths_extra',0)>0 for a in xs),
                  **{g+'_seconds':v['seconds'][mask].sum() for g,mask in zip(grp,masks)})
        out.append(info)
        print('%-11s %5d %7.2fs %.2f t/s diff %d gap %d'%(mode,info['calls'],info['seconds'],info['tps'],info['disagrees'],info['worst_prefix']))
    def save(name,t):
        path1=Path('results')/(Path(path).stem+'.'+name+'.csv')
        with path1.open('w') as f:
            w=csv.DictWriter(f,fieldnames=t[0]);w.writeheader();w.writerows(t)
    save('summary',out)
    pairs=summary(modes);save('pairs',pairs)
    for u in pairs:
        if (u['mode'] in ('reinvest','closed','pair') and u['measure']=='seconds' and u['ref'] in ('single','trim','deep','always','raw','plain')):
            print('%s/%s time reduction %.2f%% [%.2f,%.2f]'%(u['mode'],u['ref'],u['saved_pct'],u['lo'],u['hi']))
if __name__=='__main__':
    for p in sys.argv[1:]:aggregate(p)
