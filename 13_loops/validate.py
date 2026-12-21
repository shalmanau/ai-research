"""Checks on fixed pairs, stored checkpoints, reported outcomes and counterfactual data."""
from experiment import t,np,pd,ROOT,SEEDS,MODES,T,N,ans,pairs,take,evaluate
from transfer import load
from analysis import tables
def validate():
    d,r,p,h=tables()
    s,a,b,c,y=pairs()
    assert y.shape==(4096,5) and (y.sort(1).values.diff(dim=1)>0).all()
    assert t.equal(ans(s,t.stack([b[:,0],a[:,1]],1)),y[:,1])
    assert t.equal(ans(s,t.stack([a[:,0],b[:,1]],1)),y[:,2])
    assert t.equal(a[:,1],c[:,1])
    assert len(d)==1920 and not d.duplicated(['seed','mode','condition','step']).any()
    assert len(r)==384 and len(p)==160 and len(h)==240
    assert (p.box+p.prize+p.neither==1024).all()
    assert not p.duplicated(['seed','excluded','method']).any()
    assert not r.duplicated(['seed','step','method']).any()
    for data in [d,r]:
        z=data[['aa','ba','ab','bb','ca','other']].values
        assert np.all(z>=0) and np.allclose(z.sum(1),1) and np.allclose(z*4096,(z*4096).round())
    for _,g in d.groupby(['seed','mode']):
        for cond in ['same','both']:
            assert len(g[g.condition==cond].aa.unique())==1
    assert (d.query('step==0 and condition=="swap"').aa.values==d.query('step==0 and condition=="same"').aa.values).all()
    assert (d.query('step==5 and condition=="swap"').bb.values==d.query('step==5 and condition=="both"').bb.values).all()
    # An explicit trace from the viewer.
    f=np.load(ROOT/'examples_base.npz')
    assert all(f[f'swap{i}'][0]==v for i,v in enumerate([6,1,1,4,4,4]))
    for mode in MODES:
        f=np.load(ROOT/f'examples_{mode}.npz')
        for k,m in [('a',a),('b',b),('c',c),('paths',y)]:
            assert np.array_equal(f[k],m[:32].numpy())
    return 'Проверены 4 096 пар, 64 сети и все условия трёх дополнительных проверок.'

def replay():
    raw=tables()[0]
    rows=[]
    for seed in SEEDS:
        for mode in MODES:
            rows.extend(evaluate(load(seed,mode),seed,mode))
    z=pd.DataFrame(rows,columns=raw.columns).sort_values(['seed','mode','condition','step']).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw.astype(z.dtypes),z,check_exact=True)
    return raw
if __name__=='__main__':
    print(validate())
    print(len(replay()),'строк пересчитаны по весам и совпадают с основной серией')
