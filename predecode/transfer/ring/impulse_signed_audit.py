"""Audit signed radial selection, early exit controls and depth transfer with paired article intervals."""
from impulse_audit import *
DEST=ROOT/'signed'
PIV=ROOT/'pivots'
def rounded(x):
    u=int(np.float32(x).view(np.uint32))
    return float(np.uint32((u+32767+((u>>16)&1))&0xffff0000).view(np.float32))
def stat10(x):
    return dict(zip(('lo','hi','lo10','hi10'),np.quantile(x,[.025,.975,.0025,.9975])))
def load(tag):
    root=DEST/tag
    info=json.loads((root/'choices.json').read_text())
    assert json.loads((DEST/'frozen.json').read_text())[tag]==sha(root/'choices.json')
    for f,value in info['raw'].items():assert sha(root/f)==value
    return info
def check():
    stable=[];first=[]
    for tag in MODELS:
        dst=DEST/tag;info=load(tag)
        vocab=128000 if tag=='muon' else 50256
        assert info['ids']==np.random.default_rng(711043).choice(vocab,6,replace=False).tolist()
        assert info['replicas']==np.random.default_rng(712992).choice(vocab,192,replace=False).reshape(32,6).tolist()
        assert not set(info['ids'])&set(sum(info['replicas'],[]))
        runs=read(dst/'choices.csv')
        for ks,data in info['data'].items():
            k=int(ks);L=info['L'];a=info['a']
            w,q,Q,P=np.load(dst/f'columns-{k}.npy').astype(float).T
            assert np.allclose(Q,np.abs(w)*q,rtol=1.e-6)
            assert abs(P.sum()-data['truth'])/max(1.,data['strength'])<2.e-5
            ids={'outward':int(np.where(P>0,Q,-np.inf).argmax()),'projection':int(P.argmax()),
                 'q_last':int(q.argmax()),'Q_last':int(Q.argmax())}
            ids.update(q_fixed=ids['q_last'],Q_fixed=ids['Q_last'],outward_fixed=ids['outward'])
            for name,c in data['cases'].items():
                rows=[r for r in runs if r['method']==name and r['k']==ks]
                assert [int(r['group']) for r in rows]==list(range(-1,32))
                if c is None:
                    assert P.max()<=0
                    continue
                assert ids[name]==c['col']
                i=c['col']
                assert c['before']==w[i] and c['P']==P[i] and c['q']==q[i] and c['Q']==Q[i]
                assert c['rank_P']==1+sum(P>P[i]) and c['rank_Q']==1+sum(Q>Q[i])
                assert all(float(rows[0][key])==value for key,value in c.items())
                first.append(dict(model=tag,k=k,method=name,**c,positive=data['positive'],sum_P=data['sum_p']))
                address=lambda r:tuple(int(r[key]) for key in ('j','row','col'))
                for r in rows:
                    if not r['col']:continue
                    beta=(L-k)/max(1,k-a-int(not name.endswith('_fixed')))
                    delta=float(r['s'])*float(r['speed'])*beta/float(r['gain'])
                    assert beta==float(r['beta']) and np.isclose(delta,float(r['raw_delta']))
                    assert rounded(float(r['before'])+delta)==float(r['after'])
                    if name in ('outward','projection','outward_fixed'):
                        assert float(r['P'])>0 and delta*float(r['before'])<0
                new=[r for r in rows[1:] if r['col']]
                same=[r for r in new if address(r)==address(rows[0])]
                exact=sum(float(r['after'])==c['after'] for r in same)
                deltas=np.abs([float(r['after'])-float(r['before']) for r in same])
                weights=[float(r['after']) for r in same]
                extra=dict(lo=min(weights),hi=max(weights),median=np.median(weights),
                           cv=deltas.std()/deltas.mean()) if same else {}
                stable.append(dict(model=tag,k=k,method=name,layer=c['j'],row=c['row'],col=c['col'],
                                   after=c['after'],rank_Q=c['rank_Q'],rank_P=c['rank_P'],available=len(new),
                                   unique=len({address(r) for r in new}),same=len(same),exact=exact,**extra))
                if name in ('outward','projection'):
                    print(tag,k,name,c['row'],i,c['after'],'same',len(same),'literal',exact,'range',extra)
    mu=load('muon')['data']['8']['cases']
    assert mu['outward']['col']==762 and mu['outward']['after']==-24.
    for path,method in [('standalone-signed.json','outward'),('standalone.json','q_fixed')]:
        if not (ROOT/path).exists():continue
        cli=json.loads((ROOT/path).read_text())
        for a,b in [('row','row'),('col','col'),('before','before'),('after','after')]:assert cli[a]==mu[method][b]
        assert cli['rollback_verified'] and cli['new_depth']==8
    write(first,DEST/'selection.csv');write(stable,DEST/'stability.csv')

def audit():
    stats=[];effects=[]
    blocked={z['article'] for k in MODELS for z in json.loads((ROOT/k/'eval.json').read_text())['source']['articles']}
    blocked|={z['article'] for z in json.loads((ROOT/'equiv/articles.json').read_text())['articles']}
    blocked|={z['article'] for k in MODELS for z in json.loads((ROOT/'delay'/(k+'-windows.json')).read_text())['articles']}
    for tag in MODELS:
        dst=DEST/tag;info=load(tag)
        cfg=json.loads((dst/'windows.json').read_text())
        old=json.loads((PIV/tag/'windows.json').read_text())
        assert all(cfg[k]==old[k] for k in ('articles','ids'))
        test={item['article'] for item in cfg['articles']}
        assert len(test)==16 and min(test)>=100 and not test&blocked
        teacher=None
        for ks,entries in cfg['cases'].items():
            k=int(ks)
            with np.load(dst/f'articles-{k}.npz') as data:
                names=data['methods'].tolist();z=data['scores'].astype(float)
            assert names==['teacher','ordinary','advance']+list(entries)
            assert z.shape==(len(names),16,43,4) and np.isfinite(z).all() and (z[0,:,:,0]==0.).all()
            assert np.isin(z[:,:,:,2:],(0,1)).all()
            if teacher is None:teacher=z[0]
            assert np.array_equal(teacher,z[0])
            if k==info['k']:
                with np.load(PIV/tag/'text.npz') as data:
                    assert np.array_equal(z[[names.index(x) for x in data['methods']]],data['scores'])
            for name,recipe in info['data'][ks]['cases'].items():
                ref=entries[name]
                if not recipe:
                    assert ref is None and np.array_equal(z[names.index(name)],z[1])
                else:assert all(recipe[key]==value for key,value in ref.items())
            for a,x in entries.items():
                for b,y in entries.items():
                    if x==y:assert np.array_equal(z[names.index(a)],z[names.index(b)])
            groups={name:y.mean(1)*S for name,y in zip(names,z)}
            den=groups['ordinary'][:,0]
            w=np.random.default_rng(744103).multinomial(16,np.full(16,1/16),size=20000)/16
            for name,y in groups.items():
                fraction=1-y[:,0].mean()/den.mean()
                stats.append(dict(model=tag,k=k,method=name,**dict(zip(FIELDS,y.mean(0))),fraction=fraction,
                                  **stat10(1-(w@y[:,0])/(w@den))))
                if name in ('ordinary','advance','outward','Q_last','projection','outward_fixed'):
                    print(tag,k,name,np.round(y.mean(0),5),'KL %',round(fraction*100,2))
            for right in names:
                if right=='outward':continue
                delta=(groups['outward']-groups[right])*GAIN
                for i,key in enumerate(FIELDS):
                    g=delta[:,i]
                    effects.append(dict(model=tag,k=k,left='outward',right=right,metric=key,gain=g.mean(),
                                        **stat10(w@g),wins=(g>0).sum(),p_sign=sign_p(g)))
    write(stats,DEST/'scores.csv');write(effects,DEST/'effects.csv')
if __name__=='__main__':
    check()
    if '--singles' not in sys.argv:audit()
