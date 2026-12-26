"""Offline BT cost, cross-fit leakage and diagnostic checks, synthetic fixtures."""
from cheap_control import policy, features, report, score, np
from thought.test_score import examples
import contextlib, io, copy, tempfile
from pathlib import Path

def independent_cost(row,cap,method=None):
    """Direct sum, using each token's own context length including itself."""
    blocks=96 if row['model']=='14' else 192
    width=2048
    block=2*4*width**2 + 2*3*width*5632
    head=2*width*49152
    def segment(start,n,projections):
        return sum(blocks*(block+4*width*p) for p in range(start+1,start+n+1))+head*projections
    ans=1 if row['domain']=='arc' else 12
    def answer(p):return segment(p,7,4)+segment(p+7,ans-1,ans-1)
    n=row['length']
    k=row['trace'][str(cap)]['used']
    total=segment(0,n,1)+segment(n,k,k)+answer(n+k)
    if method and not row['trace']['48']['ended']:
        if cap>48:total+=answer(n+48)
        lengths={'native':(),'uncertain':(),'project':(),'entropy':(),'margin':(),'drift':(),
                 'challenge':(24,),'pair':(21,24)}.get(method,(7,))
        total+=sum(segment(n+48,L,4) for L in lengths)
    return total*1e-12

def make():
    rows=list(examples(40))
    rng=np.random.default_rng(107)
    for r in rows:
        r.update(rank=r['id'],split='train')
        for q in r['trace'].values():
            q['cost']=12 if r['domain']=='gsm' else 1
            q['branches']['r3']['log']+=rng.normal(0.0,0.3,size=4)
            for branch in q['branches'].values():branch['log']=branch['log'].tolist()
    return rows

def costs(rows):
    n=0
    for model in ('14','26'):
        for sample in [rows[0],rows[2]]:
            for stop in (0,32,48,49,82,120,191,192,9999):
                r=copy.deepcopy(sample);r['model']=model
                for c,t in r['trace'].items():t.update(used=min(stop,int(c)),ended=stop<=int(c))
                for cap in (48,120,192):
                    for mode in (None,'native','uncertain','shift','mirror','other','key','value','unsigned','challenge','pair',
                                 'project','entropy','margin','drift'):
                        actual=score.bill(r,cap,mode)
                        expected=independent_cost(r,cap,mode)
                        assert abs(actual-expected)<1e-11
                        n+=1
    print(n,'ideal unpadded dense cost checks passed')
    # Demonstrate why a fitted cutoff cannot be called a hard budget guarantee.
    r=copy.deepcopy(rows[2])
    s=np.linspace(1.,.1,128)
    budget=np.full_like(s,score.bill(r,120))
    early=np.full_like(s,score.bill(r,48,'shift'))
    long=np.full_like(s,score.bill(r,192,'shift'))
    r['trace']['192'].update(used=120,ended=True)
    short=np.full_like(s,score.bill(r,192,'shift'))
    threshold=score.choose(s,early,short,budget)
    ratio=lambda expense:np.where(s>threshold,expense,early).sum()/budget.sum()
    print('Synthetic stop at 120 (fit) vs 192 (evaluation), same cutoff, relative cost',
          round(ratio(short),5),round(ratio(long),5))
    assert ratio(short)<=1 and ratio(long)>1.05

def official(rows):
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as dest:
        with contextlib.redirect_stdout(io.StringIO()):
            return score.report(rows,Path(dest)/'synthetic')

def leakage(rows):
    base=official(rows)
    for name in ['native','mirror','shift']:
        same=policy(rows,name)
        for k in ('hit','go','score','price'):np.testing.assert_array_equal(base[name][k],same[k])
    extra=policy(rows,'extra')
    for k in ('hit','go','score','price'):np.testing.assert_allclose(base['project'][k],extra[k],atol=1.e-10)
    for r in rows:
        assert len(features(r,'extra'))==len(features(r,'shift'))
        clean=copy.deepcopy(r)
        clean['trace']={'48':clean['trace']['48']}
        clean['trace']['48'].pop('hit')
        assert features(r,'extra')==features(clean,'extra')
    encrypted=copy.deepcopy(rows)
    held=np.array([int(r['sha'][:8],16)%4==2 for r in rows])
    for i in np.flatnonzero(held):
        for c in ('48','120','192'):
            z=encrypted[i]['trace'][c]
            z['hit']=1-z['hit']
            if c!='48':
                z.update(used=60,ended=1)
                for b in z['branches'].values():b['log']=[8.,8.,8.,8.]
    rescored=official(encrypted)
    for name,res in base.items():
        if res['score'] is None:continue
        for k in ('score','go'):
            np.testing.assert_array_equal(res[k][held],rescored[name][k][held])
    print('Changing held-out labels and future prices/logits preserves all held-out predictions and decisions')
    print('Extrapolation uses same feature count as shift; native/mirror/shift/project replay agrees with official scoring')
    with contextlib.redirect_stdout(io.StringIO()):report(rows)

def auc_examples():
    d=np.r_[np.ones(14),-np.ones(2),np.ones(2),-np.ones(14)]
    p=np.repeat([.8,.2],16)
    a=[score.auc(d[:16],p[:16]),score.auc(d[16:],p[16:]),score.auc(d,p)]
    assert a==[.5,.5,.875]
    print('Synthetic two-domain AUC, no within-task information: local AUCs and pooled AUC',a)
    y=np.concatenate([np.r_[np.ones(k),-np.ones(16-k)] for k in (1,5,11,15)])
    fold=np.repeat(np.arange(4),16)
    pred=np.array([y[fold!=i].mean() for i in fold])
    local=[score.auc(y[fold==i],pred[fold==i]) for i in range(4)]
    print('Synthetic cross-fitted intercept only, fold AUCs and pooled AUC',local,score.auc(y,pred))
    assert all(a==.5 for a in local) and score.auc(y,pred)<.3
if __name__=='__main__':
    rows=make();costs(rows);leakage(rows);auc_examples()
