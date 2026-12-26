"""BC. Reconcile both draws of 2,048-token passages. Reconstruct aggregates from all token metrics."""
from distant_audit import counts,band,read,recovery,summary,effect
from panel_stats import save,convert,np,Path,json,csv
def results(root,src):
    expected=json.loads(Path('reports/native/long-data',src+'.json').read_text())
    actual=json.loads((root/(src+'-edit.json')).read_text())
    assert actual==expected
    n=len(expected['segments'])
    with np.load(root/(src+'-edit.npz')) as x:
        scores=dict(zip(x['keys'],x['stats']))
    assert sorted(scores)==sorted(['raw-10','raw-9','raw-8','az-2','feedback-2','radial-2','fixed-2','pulse-2'])
    for k,row in scores.items():convert(row,(n,2043))
    table=list(csv.DictReader(open(root/(src+'-edit.csv'))))
    for r in table:
        p,q=int(r['left']),int(r['right'])
        obs=scores[r['method']][:,p-4:q-4].mean((0,1),dtype='d')*[100.,100.,1.,1.]
        assert int(r['sequences'])==n and int(r['positions'])==(q-p)*n
        np.testing.assert_allclose(obs,[float(r[k]) for k in ('agree','accuracy','nll','kl')],atol=2.e-8)
    windows=sorted(set((int(r['left']),int(r['right'])) for r in table))
    assert len(windows)==12 and len(table)==96
    other,start,n2=read(root,src)
    assert start==4 and n==n2
    checks=[]
    for name in ['raw-10','raw-9','raw-8']:
        diff=np.abs(scores[name]-other[name])
        checks.append(dict(src=src,method=name,positions=n*2043,max_nll=diff[...,2].max(),mean_nll=diff[...,2].mean(),
            max_kl=diff[...,3].max(),mean_kl=diff[...,3].mean(),different_agree=int(diff[...,0].sum()),different_acc=int(diff[...,1].sum())))
        print(checks[-1],flush=True)
        assert np.all(diff.mean((0,1))<.003)
    return n,{**other,**scores},windows,checks
def summarize(src,n,scores,windows,boot):
    totals=[];comparisons=[];rates=[]
    for p,q in windows:
        label=f'{src}/{p}-{q}'
        data=band(scores,4,p,q)
        totals.extend(summary(label,data,boot,n*(q-p)))
        for treatment in ['az-2','feedback-2','radial-2','fixed-2','pulse-2','lead-8']:
            for target in ['raw-8','raw-9','raw-10','lead-8']:
                if target==treatment:continue
                comparisons.extend(effect(label,data,boot,treatment,target))
            f,fb=recovery(data,boot,treatment,'raw-8')
            lo,hi=np.quantile(fb,[.025,.975])
            rates.append(dict(src=src,p=p,q=q,method=treatment,share=f,lo=lo,hi=hi))
            if treatment=='az-2' and (p,q) in [(4,127),(4,2047),(1024,2047)]:
                print(label,'KL drop AZ',np.round([f,lo,hi],5),flush=True)
    return totals,comparisons,rates
def test():
    # Synthetic packet with fixed KL between distributions, analytically known relative improvement.
    n=3
    scores={}
    for i,k in enumerate(['az-2','feedback-2','radial-2','fixed-2','pulse-2','lead-8','raw-8','raw-9','raw-10']):
        x=np.ones((n,2043,4));x[...,2]=2.;x[...,3]=0.1*(i+1)
        if k=='raw-10':x[...,3]=0.
        scores[k]=x
    a,b,c=summarize('synthetic',n,scores,[(4,127),(4,2047),(1024,2047)],counts(n))
    assert len(a)==27 and len(b)==3*(4*6-1)*4 and len(c)==18
    assert np.allclose([c[0][q] for q in ('share','lo','hi')],[6/7]*3)
    print('3 artificial passages, numerical checks passed')
def main():
    root=Path('data/fired')
    allrows=[[],[],[],[]]
    for src in ('pg','ru'):
        n,scores,windows,checks=results(root,src)
        for group,r in zip(allrows,[*summarize(src,n,scores,windows,counts(n,seed=822913)),checks]):group.extend(r)
    for k,g in zip(['tasks','paired','shares','replicate'],allrows):save('results/bc-long-'+k+'.csv',g)
if __name__=='__main__':
    import sys
    test() if '--test' in sys.argv else main()
