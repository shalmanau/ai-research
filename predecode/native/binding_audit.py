"""Audit all word choices, counterfactual pairings and balanced marginal distributions."""
from pathlib import Path
import numpy as np,csv,json,hashlib,sys
def write(dest,rows):
    with open(dest,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def summary(folder=Path('data/binding'),quick=False):
    a=folder/'bindings.json';raw=a.read_bytes()
    if not quick:assert hashlib.sha256(raw).hexdigest()=='78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d'
    data=json.loads(raw)
    table=data['rows'];words=np.array(data['names'],dtype='int64')
    n=len(table);index=np.arange(n)
    assert words.shape==(2,28) and len(set(words.flatten()))==56
    assert n==(4 if quick else 4368) and len({tuple(v['ids']) for v in table})==n
    info={k:np.array([v[k] for v in table]) for k in ('group','role','name','frame','query','kind','idx','goal','alt','n')}
    globals_={tuple(r[s] for s in ('kind','frame','role','name','query')):j for j,r in enumerate(table)}
    assert len(globals_)==len(table)
    goal=info['goal'];alt=info['alt']
    assert all(v['ids'].count(v['goal'])==1 and v['n']==len(v['ids']) for v in table)
    assert np.array_equal(words[info['group'],info['idx']],goal) and not (alt==goal).any()
    assert np.array_equal(words[info['group'],(info['idx']+14)%28],alt)
    i0=[];i1=[];j0=[];j1=[]
    if not quick:
        for f in range(4):
            for r in range(12):
                for i in range(14):
                    def row(j,h):return globals_['dual',f,r,j,h]
                    p,q,a,b=(row(j,h) for j in (i,i+14) for h in (0,1))
                    i0.append(p);i1.append(q);j0.append(a);j1.append(b)
                    assert goal[p]==goal[b]==alt[a]==alt[q] and goal[q]==goal[a]==alt[b]==alt[p]
                    # Same question with the two assignments exchanged.
                    def exchange(it):
                        return [alt[p] if k==goal[p] else goal[p] if k==alt[p] else k for k in table[it]['ids']]
                    assert exchange(p)==table[a]['ids'] and exchange(q)==table[b]['ids']
                    # Both questions must agree up to the final name mention.
                    for k,l in [(p,q),(a,b)]:
                        ids=table[k]['ids'];cut=max(ids.index(goal[k]),ids.index(alt[k]))+1
                        assert ids[:cut]==table[l]['ids'][:cut]
        assert len(set(i0+i1+j0+j1))==2688
    with np.load(folder/'scored.npz') as z:stats=z['stats'].astype('d');methods=list(z['methods'])
    assert len(set(methods))==24 and stats.shape==(24,n,34) and np.isfinite(stats).all()
    assert np.all(stats[...,1]>=1) and np.all(stats[...,3]>=-2.e-5)
    assert np.all(stats[...,0]==stats[...,0].astype(int)) and np.all((stats[...,0]>=0)&(stats[...,0]<128256))
    teacher=methods.index('raw@10')
    assert np.all(stats[...,5]==stats[teacher,:,0]) and np.abs(stats[teacher,:,3]).max()<2e-5
    candidates=stats[:,:,6:]
    ok=(stats[...,0]==goal)
    pos=candidates[:,index,info['idx']]
    neg=candidates[:,index,(info['idx']+14)%28]
    assert np.all((stats[...,1]==1)|~ok)
    assert np.all(1+(candidates>pos[...,None]).sum(-1)<=stats[...,1])
    agree=stats[...,0]==stats[...,5]
    paired=(pos>neg)+.5*(pos==neg)
    forced=(np.argmax(candidates,-1)==info['idx'])
    assert not (ok&~forced).any()
    nll=stats[...,2];kls=stats[...,3]
    assert (nll>=-stats[...,4]-2.e-5).all()
    assert np.abs((nll+stats[...,4])[ok]).max(initial=0)<2.e-5
    s0=methods.index('raw@8');az=methods.index('az@8')
    print(n,'prompts',stats.shape,'best outputs and margin checks passed',flush=True)
    records=json.load(open('demo/weight/recordings.json'))
    assert table[0]['ids']==records['prompts'][12]['ids']
    for label,q in [('raw',0),('az',1),('feedback',2),('delay',3)]:
        row=records['prompts'][12]['rows'][q]
        for k,best in row['top'].items():
            m=label+'@'+k
            if m not in methods:continue
            val=stats[methods.index(m),0]
            assert val[0]==best[0][0] and abs(np.exp(val[4])-best[0][1])<.0004
    if quick:return
    output=[];test=[];strat=[];deltas=[];flip=[]
    dual=info['kind']=='dual'
    def compare_rows(z,v):
        same=(z&v).sum();fixed=(z&~v).sum();damaged=(~z&v).sum()
        return dict(n=len(z),delta_pp=100*(fixed-damaged)/len(z),fixed=int(fixed),damaged=int(damaged),both=int(same),neither=int(len(z)-same-fixed-damaged))
    def combine(q):
        return np.r_[q[i0]&q[i1],q[j0]&q[j1]],q[i0]&q[i1]&q[j0]&q[j1]
    def subgroup(m,mask):
        return dict(n=int(mask.sum()),success=int(ok[m,mask].sum()),word=100*ok[m,mask].mean(),
                 forced28=100*forced[m,mask].mean(),forced2=100*paired[m,mask].mean(),
                 other_name=100*(stats[m,mask,0]==alt[mask]).mean(),agree=100*agree[m,mask].mean(),
                 mean_loss=nll[m,mask].mean(),kl=kls[m,mask].mean(),mrr=(1./stats[m,mask,1]).mean())
    for name in ['demo','single','dual','first','second']:
        mask=info['kind']==name if name in ['demo','single','dual'] else dual&(info['query']==int(name=='second'))
        assert np.ptp(np.bincount(info['idx'][mask]))==0
        for m,label in enumerate(methods):
            output.append(dict(set=name,method=label,**subgroup(m,mask)))
            deltas.append(dict(set=name,method=label,against=methods[s0],**compare_rows(ok[m,mask],ok[s0,mask])))
        if name!='demo':
            for j in range(4):
                sel=mask&(info['frame']==j)
                for m,label in enumerate(methods):strat.append(dict(set=name,frame=j,method=label,**subgroup(m,sel)))
        if name in ('single','dual'):
            for ref in ('raw@8','raw@9','raw@10','early@8','feedback@8'):
                goal_pp=5. if ref=='raw@8' else 0.
                y=compare_rows(ok[az,mask],ok[methods.index(ref),mask])
                test.append(dict(set=name,against=ref,threshold_pp=goal_pp,reached=int(y['delta_pp']>=goal_pp),**y))
        print(name,[(k,round(100*ok[methods.index(k),mask].mean(),2)) for k in ['raw@8','az@8','feedback@8','early@8','raw@9','raw@10']])
    for m,label in enumerate(methods):
        both,quartet=combine(ok[m])
        c,d=combine(paired[m]==1)
        alt_both,alt_quartet=combine(forced[m])
        flip.append(dict(method=label,pairs=len(both),both=int(both.sum()),pair_rate=100*both.mean(),
                  groups=len(quartet),all_four=int(quartet.sum()),four_rate=100*quartet.mean(),
                  pair_forced2=100*c.mean(),four_forced2=100*d.mean(),pair_forced28=100*alt_both.mean(),four_forced28=100*alt_quartet.mean()))
        for name,arr,baseline in zip(('pair','quartet'),(both,quartet),combine(ok[s0])):
            y=compare_rows(arr,baseline)
            deltas.append(dict(set=name,method=label,against=methods[s0],**y))
            if m==az:test.append(dict(set=name,against=methods[s0],threshold_pp=3. if name=='pair' else '',reached=int(y['delta_pp']>=3.) if name=='pair' else '',**y))
    print('strict',[(flip[k]['method'],flip[k]['both'],flip[k]['all_four']) for k in (s0,az,teacher)])
    for key,vals in [('test',test),('scores',output),('pairs',flip),('strata',strat),('deltas',deltas)]:write('results/be-'+key+'.csv',vals)
if __name__=='__main__':summary(Path('cache/be-check'),True) if 'smoke' in sys.argv else summary()
