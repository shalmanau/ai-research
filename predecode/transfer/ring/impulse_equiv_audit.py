"""Document bootstrap and matrix checks for interchanging one-coordinate edits."""
from impulse_audit import *
DEST=ROOT/'equiv'
CASES=('analytic','permuted','copied','clean','high')
ANCHORS=('auto','pilot')
def pct(x):
    p=np.quantile(x,[.025,.975])
    return dict(lo=p[0],hi=p[1])

def values():
    rows=[];dist=[];checks=[]
    for line in (DEST/'choices.sha256').read_text().splitlines():
        value,path=line.split()
        assert sha(ROOT/path)==value
    for anchor in ANCHORS:
        local=DEST/anchor
        info=json.loads((local/'equivalence.json').read_text())
        assert sha(local/'trials.csv')==info['trials'] and sha(local/'columns.csv')==info['columns_sha']
        columns=read(local/'columns.csv')
        s=np.array(info['singular'])
        assert len(columns)==1536 and len(s)==48
        assert np.isclose(info['leading'],s[0]**2/(s@s))
        assert np.isclose(info['effective'],(s@s)**2/(s**4).sum())
        err=np.array([float(r['actual']) for r in columns])
        ok=np.array([int(r['eligible']) for r in columns]).astype(bool)
        assert not ok[1240] and not ok[762]
        assert ok.sum()==info['valid'] and ((err<=.02)&ok).sum()==info['passed']
        assert np.all(err+1.e-10>=np.array([float(r['ideal']) for r in columns]))
        for side in ('all','eligible'):
            x=err if side=='all' else err[ok]
            for z in (1.e-5,1.e-4,.001,.005,.01,.02,.05,.1,.25,.5,1.):
                dist.append(dict(anchor=anchor,domain=side,threshold=z,count=(x<=z).sum(),total=len(x)))
        trial=read(local/'trials.csv')
        details=read(local/'details.csv')
        assert len(trial)==len(details)==80
        for a,b in zip(trial,details):assert all(a[k]==b[k] for k in a)
        for ii in range(16):
            vals=[r for r in trial if int(r['index'])==ii]
            assert tuple(r['method'] for r in vals)==CASES
            assert len({r['col'] for r in vals[:4]})==1
            r=vals[0];c=int(r['col'])
            assert c==info['columns'][ii] and np.isclose(float(r['local']),err[c])
            assert info['permutation'][ii]!=ii and float(vals[3]['after'])==float(columns[c]['clean_after'])
        with np.load(local/'value.npz') as data:
            ids=data['ids'];num=data['num'];den=data['den']
        assert np.array_equal(ids,np.random.default_rng(711733).choice(128000,24,replace=False))
        assert num.shape==(80,24,8) and den.shape==(24,8)
        D=num.sum((1,2))/den.sum()
        assert np.allclose(D,[float(r['D']) for r in details],rtol=1.e-8)
        # Each resample keeps all edits and cycles for a single ID together.
        w=np.random.default_rng(869723).multinomial(24,np.full(24,1/24),size=20000)/24
        draws=(w@num.sum(-1).T)/(w@den.sum(-1))[:,None]
        cond={}
        for case in CASES:
            ix=[i for i,r in enumerate(details) if r['method']==case]
            x=D[ix];q=np.median(draws[:,ix],axis=1);cond[case]=q
            obs=np.median(x)
            rows.append(dict(anchor=anchor,method=case,median=obs,**pct(q),minimum=x.min(),maximum=x.max(),
                             mean=x.mean(),below10=(x<.1).sum(),count=len(ix)))
            print(anchor,case,'D',np.round([x.min(),obs,x.max()],6),'CI',np.quantile(q,[.025,.975]))
        for name in CASES[1:]:
            a,b=(next(r['median'] for r in rows if r['anchor']==anchor and r['method']==k) for k in (name,'analytic'))
            checks.append(dict(anchor=anchor,comparator=name,fold=a/b,**pct(cond[name]/cond['analytic'])))
    write(rows,DEST/'values.csv');write(dist,DEST/'mass.csv');write(checks,DEST/'ratios.csv')

def articles():
    cfg=json.loads((DEST/'articles.json').read_text())
    source=json.loads((ROOT/'muon/eval.json').read_text())['source']['articles']
    old={x['article'] for x in source};new={x['article'] for x in cfg['articles']}
    assert len(new)==12 and not new&old
    with np.load(DEST/'articles.npz') as z:
        names=z['methods'].tolist();scores=z['scores'].astype(float)
    assert scores.shape==(20,12,43,6) and np.isfinite(scores).all()
    assert np.isin(scores[...,4:],(0,1)).all()
    for i,k in enumerate(('teacher','auto','pilot')):assert (scores[names.index(k),:,:,i]==0).all()
    means=scores.mean(2)*np.array([1.,1.,1.,1.,100.,100.])
    metrics={name:value for name,value in zip(names,means)}
    w=np.random.default_rng(86592).multinomial(12,np.full(12,1/12),size=20000)/12
    rows=[];tests=[]
    for anchor,j in zip(ANCHORS,(1,2)):
        den=metrics['ordinary'][:,j]
        for name,v in metrics.items():
            if name not in ('teacher','ordinary','auto','pilot') and not name.startswith(anchor+'-'):continue
            val=v.mean(0)
            q=(w@v[:,j])/(w@den)
            D=val[j]/den.mean()
            rows.append(dict(anchor=anchor,method=name,D=D,**pct(q),**dict(zip(cfg['fields'],val))))
        selected={}
        for case in ('analytic','permuted'):
            x=np.stack([metrics[f'{anchor}-{case}-{i}'][:,j] for i in range(4)])
            draws=(w@x.T)/(w@den)[:,None]
            point=np.median(x.mean(1)/den.mean())
            med=np.median(draws,axis=1)
            tests.append(dict(anchor=anchor,metric=case,value=point,**pct(med)))
            selected[case]=(point,med)
        (a,ar),(p,pr)=selected['analytic'],selected['permuted']
        tests.append(dict(anchor=anchor,metric='fold',value=p/a,**pct(pr/ar)))
        print(anchor,'text ratio',np.round([a,p,p/a],5))
    write(rows,DEST/'texts.csv');write(tests,DEST/'text_summary.csv')
if __name__=='__main__':
    values()
    if '--singles' not in sys.argv:articles()

