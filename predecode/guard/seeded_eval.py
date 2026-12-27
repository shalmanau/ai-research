"""Independent, paired verification of complete real decoded requests, generic report for CM and CQ."""
import sys,json,numpy as np,csv,hashlib,math,random
from pathlib import Path
from collections import Counter
def save(name,rows):
    assert rows
    with open(Path('results')/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def schedule(a):
    s=a['ends']
    assert len(s)==a['calls'] and len(s)>0 and s[-1]==a['tokens']
    q=np.diff([0]+s)
    bound=a['maximum'] if 'maximum' in a else 16
    assert min(q)>0 and max(q)<=1+bound
    assert 0<=a['nodes']<=bound*len(s) and a['positions']==a['nodes']+len(s)
    assert a['seconds']>0 and math.isfinite(a['seconds'])
    return np.repeat(np.arange(1,len(q)+1),q)
def margin(r):
    a=r['certificate'];t=r['tokens'];s=r['ends']
    b=a['worst'];p=a['prices'];rad=a['radii']
    assert len(rad)==r['calls']==a['calls'] and a['n']==t==len(p)
    assert 650000<=min(p)<=max(p)<=4650000 and b==min(rad)>0
    assert sum(p[:-1])==a['sum_before_last']
    assert sum(rad[:-1])==a['paid']
    gaps=[sum(p[:j])-sum(rad[:i+1]) for i,j in enumerate(s[:-1])]
    assert a['prefix_gap']==min(gaps,default=None) and min(gaps,default=0)>=0
    cost=np.cumsum([0]+p[:-1])
    bound=np.minimum(np.arange(1,t+1),1+cost//b)
    assert np.all(schedule(r)<=bound)
    assert a['upper']==int(bound[-1])
    for i,(l,h) in enumerate(zip([0]+s,s[:-1])):assert sum(p[l:h])>=rad[i]
    return a
def alignment(rows,groups,claim):
    audit=[]
    for i,g in enumerate(groups):
        arm=g['modes']
        plan={k:schedule(r) for k,r in arm.items()}
        for name,ref in claim:
            a=arm[name];b=arm[ref]
            equal=a['sha']==b['sha']
            if equal:
                assert a['tokens']==b['tokens']
                lag=int((plan[name]-plan[ref]).max())
                assert lag==0
                if a['larger_lag'] is not None:assert a['larger_lag']==lag
            audit.append(dict(request=i,task=g['task'],index=g['index'],method=name,ref=ref,
                              same=int(equal),prefixes=a['tokens'] if equal else 0,worst=lag if equal else None))
    return audit
def summarize(what,stem,trials,modes,refs,highlights,setup,draws=10000):
    classes=sorted({x['task'] for x in trials})
    rng=np.random.default_rng(625347)
    cols=np.array([v['task'] for v in trials])
    n=len(trials)
    samples=np.concatenate([rng.choice(np.flatnonzero(cols==c),size=(draws,int(sum(cols==c)))) for c in classes],axis=1)
    assert samples.shape==(draws,n)
    pre=np.asarray([u['prefill'] for u in trials])
    data={};overall=[];paired=[];by=[]
    for name in modes:
        seq=[u['modes'][name] for u in trials]
        for r in seq:schedule(r)
        if name=='single':assert all(a['tokens']==a['calls'] for a in seq)
        val={a:np.asarray([v[a] for v in seq]) for a in ('tokens','calls','nodes','positions','seconds')}
        val['total']=val['seconds']+pre
        val['setup']=val['total']+setup.get(name,0.)/n
        val['prep']=np.asarray([a.get('preparation',0.) for a in seq])
        val['compute']=val['seconds']-val['prep']
        val['planner']=np.asarray([a.get('planning',a.get('overhead',0.)) for a in seq])
        val['model']=np.asarray([a.get('execution',a['seconds']-a.get('overhead',0.)) for a in seq])
        assert val['compute'].min()>0 and val['model'].min()>0
        err=np.array([v['sha']!=u['modes']['single']['sha'] for v,u in zip(seq,trials)])
        for k,r in enumerate(seq):
            if 'same' in r:assert bool(r['same'])!=err[k]
        forced=sum(a.get('forced',0) for a in seq)
        data[name]=val
        record=dict(mode=name,n=n,**{k:v.sum() for k,v in val.items()},tps=val['tokens'].sum()/val['seconds'].sum(),
            overall_tps=val['tokens'].sum()/val['total'].sum(),mismatch=int(err.sum()),forced=forced,
            longest=max(v.get('maximum',0) for v in seq),ended=sum(bool(v['ended']) for v in seq))
        if what=='cq':
            record.update(longest='',edits=sum(v['edits'] for v in seq),outside=sum(v['max_gap']>0 for v in seq),
                max_gap=max(v['max_gap'] for v in seq),bound=sum(v['cap'] for v in seq))
            if name in ('strict','paid_learn2'):assert record['outside']==0
        overall.append(record)
        print('%-15s %6d %6d %8.3f s %.2f t/s diff %d'%(name,record['calls'],record['positions'],record['seconds'],record['tps'],record['mismatch']))
        for c in classes:
            m=(cols==c)
            by.append(dict(task=c,mode=name,n=int(sum(m)),**{k:v[m].sum() for k,v in val.items()},mismatch=int(err[m].sum())))
    for key in ('calls','seconds','total','setup','compute','positions'):
        totals={name:u[key][samples].sum(1) for name,u in data.items()}
        for name,a in data.items():
            for ref in refs:
                if ref==name:continue
                b=data[ref]
                frac=100*(1-totals[name]/totals[ref])
                lo,hi=np.percentile(frac,[2.5,97.5])
                x=a[key];y=b[key]
                q=dict(mode=name,ref=ref,measure=key,n=n,amount=x.sum(),control=y.sum(),saving=100*(1-x.sum()/y.sum()),lo=lo,hi=hi,
                    mean=100*(1-np.mean(x/y)),median=100*(1-np.median(x/y)),wins=int(np.sum(x<y)),loss=int(np.sum(x>y)),max_ratio=float(max(x/y)))
                paired.append(q)
                if (name,ref) in highlights and key in ('calls','seconds'):
                    print('%s/%s %s %.2f [%.2f,%.2f]'%(name,ref,key,q['saving'],lo,hi))
    save(stem,overall);save(stem+'-paired',paired);save(stem+'-task',by)

def cm(path):
    d=json.loads(Path(path).read_text());m=d['meta'];trials=d['trials'];modes=m['mode']
    stem=Path(path).stem.replace('-hardware','')
    claim=[('fixed8','fixed4'),('shared8','shared4'),('shared4','trim'),('plain4','plain_trim')]
    print(stem,len(trials),'of',4*m['n'],'complete',d['complete'],'graphs',m['graphs'],'setup',round(m['table_seconds'],2))
    assert len({g['sha'] for g in d['warm']+trials})==len(trials)+2
    for g in d['warm']:
        assert g['vanilla']==g['modes']['single']['sha']
        for k,r in g['modes'].items():
            schedule(r)
            if k=='margin4':margin(r)
    if not trials:return
    assert len(trials)%4==0
    assert all(len(set(g['order']))==len(modes) and set(g['order'])==set(modes) for g in trials)
    assert len(set(Counter(v['task'] for v in trials).values()))==1
    assert sum(v['prefill'] for v in trials)>0
    cert=[]
    for g in trials:
        row=g['modes']['margin4'];a=margin(row)
        cert.append(dict(task=g['task'],index=g['index'],tokens=a['n'],n=a['calls'],cap=a['upper'],unlisted=a['unlisted'],
                         paid=a['paid'],cost=a['sum_before_last'],min_price=a['worst'],slack=a['prefix_gap']))
    print('margin sum',sum(v['n'] for v in cert),'cap',sum(v['cap'] for v in cert),'prefixes',sum(v['tokens'] for v in cert))
    save(stem+'-gaps',cert)
    audit=alignment(modes,trials,claim)
    save(stem+'-nested',audit)
    print('checks',len(audit),'equal',sum(v['same'] for v in audit),'prefixes',sum(v['prefixes'] for v in audit))
    focus=[('shared4',q) for q in ('single','plain4','fixed4','trim','blend4','shared_chain')]+[
        ('margin4',q) for q in ('single','shared4','blend4')]+[('shared8','single'),('trim','single')]
    setup={name:m['table_seconds'] for name in modes if name not in ('copy','single')}
    summarize('cm',stem,trials,modes,modes,focus,setup)
def cq(path):
    d=json.loads(Path(path).read_text());m=d['metadata'];g=d['groups'];modes=m['arms'];n=len(g)
    stem=Path(path).stem.replace('-hardware','')
    print(stem,n,'of',len(m['selected']),'oversize',m['oversize'],'setup',round(m['setup'],3))
    assert [r['task'] for r in g]==m['selected'][:n]
    assert len({v['prompt'] for v in g})==n
    rng=random.Random(m['key'])
    for r in g:
        order=list(modes);rng.shuffle(order)
        assert order==[z['mode'] for z in r['rows']]
        assert r['distinct']==len({z['sha'] for z in r['rows']})
        r['index']=r['task'];r['task']='CanItEdit';r['modes']={z['mode']:z for z in r['rows']}
        for a in r['rows']:
            assert 0<a['tokens']<=m['limit']
            cost=100*a['tokens']+529*m['width']*a['edits']
            assert a['cap']==(cost+100*m['width']+99)//(100*m['width']+100)
            assert a['max_gap']>=a['calls']-a['cap']
    setup={a:m['setup'] for a in modes if a.startswith(('paid','free'))}
    focus=[('paid_learn2',q) for q in ('single','first','last','free_backoff','free_learn2')]+[('first','single')]
    summarize('cq',stem,g,modes,modes,focus,setup)
if __name__=='__main__':
    for fp in sys.argv[1:]:
        (cm if Path(fp).name.startswith('cm') else cq)(fp)
