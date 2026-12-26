"""Descriptive equal-price profiles and exact capacity of a fresh output symbol."""
from audit import *
def additional(root=ROOT,seeds=SEEDS):
    test,score=read('test-alias',root,seeds)
    bg,guard=read('guard',root,seeds)
    caps=[];profiles=[];efficiency=[]
    for j,seed in enumerate(seeds):
        path=root/f'source-{seed}'
        info=json.loads((path/'frontier-selection.json').read_text())
        modes=json.loads((path/'manifest.json').read_text())
        assert abs(info['random']['desired']-info['random']['achieved'])<1e-12
        for corpus in (score,guard):
            np.testing.assert_allclose(corpus['randomEqual']['moved'],corpus['donorEqual']['moved'],atol=1.e-12,rtol=0.)
        with np.load(path/'test-alias-capacity.npz') as data:
            assert np.array_equal(test['doc'],data['doc'])
            m=data['donor_mass'];u=data['top_protected'];v=data['top_donor']
        required=np.maximum(u/m,v/(m+v))
        controls=['restricted','restrictedDirect','largeRestricted','minimum','minimumDirect','minimumGlobal','fixedTransfer']
        for b in (.1,.25,.5,.75,.85,.95,1.):
            allowed=required<b
            assert np.array_equal(allowed,b*m>np.maximum(u,(1-b)*v))
            row=dict(seed=seed,b=b,n=len(m),feasible=int(allowed.sum()),ceiling=float(np.mean(allowed)))
            if b==.85:
                for k in controls:
                    hit=score[k]['extra_correct'][j]
                    assert (hit<=allowed).all() and hit.min()>=0
                    row[k]=float(hit.mean())
                    row[k+'_fraction']=float(hit.sum()/max(1,allowed.sum()))
                assert np.array_equal(score['minimum']['extra_correct'],score['fixedTransfer']['extra_correct'])
            caps.append(row)
        for tag,r in {'restricted':info['target'],**info['picked']}.items():
            price=float(guard[tag]['nll'][j].mean()-guard['base']['nll'][j].mean())
            profiles.append(dict(seed=seed,setting=tag,model=r['model'],bias=r['bias'],threshold=r['threshold'],
                       power=r['power'],dev_accuracy=r['accuracy'],dev_extra_nats=r['cost'],
                       dev_condition=r.get('on_budget',True),test_accuracy=float(score[tag]['correct'][j].mean()),
                       test_extra_nats=price,held_outside=float(guard[tag]['outside'][j].mean()),
                       harmed_outside=float(guard[tag]['broken'][j].mean())))
        # Recover token accounting without private text or a populated model cache.
        assert sha('cases.tsv')==json.loads(Path('corpus.json').read_text())['cases_sha']
        lengths=[int(line.split('\t')[3]) for line in Path('cases.tsv').read_text().splitlines() if line.startswith('train\t')]
        train={'len':np.asarray(lengths,dtype=int)}
        for tag in ('short-raw','short-center','short-global','short-direct','raw','center','global','direct',
                    'restricted','large','largeCenter','largeDirect','largeRestricted'):
            n=1280 if tag.startswith('large') else 128
            exposures=128 if tag.startswith('short-') else 1280
            tokens=int((train['len'][:n].sum()+n)*2)
            efficiency.append(dict(seed=seed,setting=tag,contexts=n,logical_pairs=exposures,
                 sequence_views=2*exposures,steps=exposures//16,supervised_tokens=2*9*exposures,
                 unique_view_tokens=tokens,logical_view_tokens=tokens*exposures//n,
                 accuracy=float(score[tag]['correct'][j].mean()),
                 extra_nats=float(guard[tag]['nll'][j].mean()-guard['base']['nll'][j].mean())))
    dump(root/'matched.csv',profiles)
    dump(root/'efficiency.csv',efficiency)
    dump(root/'capacity.csv',caps)
    grouped=[]
    for tag in dict.fromkeys(r['setting'] for r in profiles):
        rows=[r for r in profiles if r['setting']==tag]
        grouped.append(dict(setting=tag,**{k:float(np.mean([r[k] for r in rows])) for k in
            ('dev_accuracy','dev_extra_nats','test_accuracy','test_extra_nats','held_outside','harmed_outside')}))
    dump(root/'cost-profile.csv',grouped)
    print('matched and extension checks passed',len(caps),len(profiles),len(efficiency))
    for r in grouped:print(r['setting'],*[round(r[k],6) for k in ('dev_accuracy','dev_extra_nats','test_accuracy','test_extra_nats')])
if __name__=='__main__':additional()
