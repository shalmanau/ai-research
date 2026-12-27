"""Supplemental comparisons at the same total mixture mass and with identical soft scores."""
from trie_train import *

ARMS=('forced','unforced','middle','single','fallback','half-search','robust','anchor-bound')
KEYS=('nll','hit','alpha','soft','bound','covered','chosen')

@t.inference_mode()
def evaluate_extra(seed,part):
    cfg=json.loads((TRIE/'selection.json').read_text())['forced']
    assert cfg['prior']=='flat' and cfg['alpha']==.5
    records=trie_records(part,seed)
    interior=np.asarray([bool(BOUND[r['gold'][1:]].any()) for r in records])
    tab=array(records)
    q,alpha=Weights()(tab,cfg['prior'],cfg['alpha'])
    scores=[arm_value(tab,q,alpha,label,True) for label in ARMS]
    out={k:np.stack([v[k].numpy() for v in scores]) for k in KEYS}
    for i,arm in enumerate(ARMS):
        assert np.array_equal(out['alpha'][0],out['alpha'][i])
        if arm!='unforced':
            assert np.array_equal(out['hit'][i],out['hit'][0])
            assert (out['soft'][i]<=out['soft'][0]+1.e-10).all()
    with np.load(TRIE/f'{part}-{seed}.npz') as prev:
        j=prev['models'].tolist().index('fixed-forced')
        for k in KEYS:np.testing.assert_allclose(out[k][0],prev[k][j],atol=1.e-12,rtol=0.)
    np.savez_compressed(TRIE/f'extra-{part}-{seed}.npz',arms=np.asarray(ARMS),
        doc=tab['doc'].numpy(),topic=tab['topic'].numpy(),interior=interior,**out)
    print('checked',part,seed,len(tab['doc']),flush=True)

def summarize_extra():
    rows=[];groups=[]
    for part in ('books','wikipedia'):
        logs=[]
        for seed in SEEDS:
            with np.load(TRIE/f'extra-{part}-{seed}.npz') as f:logs.append({k:f[k] for k in f})
        for v in logs[1:]:
            for k in ('arms','doc','topic','interior'):assert np.array_equal(v[k],logs[0][k])
        interior=logs[0]['interior']
        topics,inv=np.unique(logs[0]['topic'],return_inverse=True)
        n=np.bincount(inv)
        if part=='wikipedia':
            rng=np.random.default_rng(88229)
            weights=rng.multinomial(len(n),np.full(len(n),1./len(n)),size=10000).astype(float)
            weights/=(weights@n)[:,None]
        for j,name in enumerate(ARMS):
            fields={k:np.stack([v[k][j] for v in logs]) for k in KEYS}
            diff=np.stack([v['nll'][j]-v['nll'][0] for v in logs])
            cross=np.bincount(inv,weights=diff.mean(0))
            success=np.stack([v['hit'][0].astype(float)-v['hit'][j] for v in logs])
            hit=np.bincount(inv,weights=success.mean(0))
            rec=dict(part=part,name=name,n=len(inv),titles=len(n),
                with_intermediate_boundary=int(interior.sum()),successful_with_boundary=int(fields['hit'][:,interior].sum()),
                **{k:float(v.mean()) for k,v in fields.items()},retained=float(fields['soft'].sum()/fields['alpha'].sum()),
                nll_minus_exact=diff.mean(),min_start=diff.mean(1).min(),max_start=diff.mean(1).max(),
                exact_hit_gain=success.mean(),wins=int((cross>0).sum()),
                min_leave_one_out=((cross.sum()-cross)/(n.sum()-n)).min())
            if part=='wikipedia':
                rec['lo'],rec['hi']=np.quantile(weights@cross,[.025,.975])
                rec['hit_lo'],rec['hit_hi']=np.quantile(weights@hit,[.025,.975])
            for i,topic in enumerate(topics):
                groups.append(dict(part=part,name=name,topic=int(topic),n=int(n[i]),
                             nll_minus_exact=cross[i]/n[i],exact_hit_gain=hit[i]/n[i]))
            rows.append(rec)
            print('extra',part,name,*[round(rec[key],6) for key in ('nll','hit','retained','nll_minus_exact')],flush=True)
    write_rows(TRIE/'extra.csv',rows)
    write_rows(TRIE/'extra-groups.csv',groups)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--audit-only',action='store_true')
    if not args.parse_args().audit_only:
        for seed in SEEDS:
            for part in ('books','wikipedia'):evaluate_extra(seed,part)
    summarize_extra()
