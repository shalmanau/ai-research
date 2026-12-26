"""Separate name probability from query dependence. Negative bias favors the second name."""
from binding_audit import *
def result():
    p=Path('data/binding');G=json.loads((p/'bindings.json').read_text())
    rows=G['rows']
    assert hashlib.sha256((p/'bindings.json').read_bytes()).hexdigest()=='78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d'
    index={(r['frame'],r['role'],r['name'],r['query']):j for j,r in enumerate(rows) if r['kind']=='dual'}
    I=np.array([[[index[f,r,i+14*order,j] for j in (0,1)] for order in (0,1)] for f in range(4) for r in range(12) for i in range(14)])
    assert I.shape==(672,2,2) and len(set(I.ravel()))==2688
    pos=np.array([r['name'] for r in rows])[I]
    goal=np.array([r['idx'] for r in rows])[I]
    assert np.array_equal(pos[:,:,0],goal[:,:,0]) and np.array_equal(pos[:,:,1],goal[:,::-1,1])
    out=[]
    with np.load(p/'scored.npz') as data:
        for name,allstats in zip(data['methods'],data['stats'].astype(float)):
            z=allstats[I]
            logits=z[...,6:]
            get=lambda m:np.take_along_axis(logits,m[...,None],axis=-1)[...,0]
            ls=get(goal)+z[...,2]
            x,y=get(pos),get(pos[:,::-1,:])
            mass=np.exp(np.logaddexp(x,y)-ls)
            assert np.min(mass)>0 and np.max(mass)<1.00001
            d=x-y
            # 2x2 Hadamard transform, indexed by name order and queried role.
            B=d.mean(-1);C=(d[:,:,0]-d[:,:,1])/2
            assert np.all((C>np.abs(B))==((d[:,:,0]>0)&(d[:,:,1]<0)))
            assert np.max(np.abs(B+C-d[:,:,0]))<1.e-6
            assert np.max(np.abs(B-C-d[:,:,1]))<1.e-6
            mix=C.mean(-1)
            assert np.max(np.abs(mix - ((x[:,0,0]-y[:,0,0])-(x[:,0,1]-y[:,0,1])+(x[:,1,0]-y[:,1,0])-(x[:,1,1]-y[:,1,1]))/4))<1.e-6
            for f in ['all',0,1,2,3]:
                sl=slice(None) if f=='all' else slice(168*f,168*(f+1))
                u,b,c,m=mass[sl],B[sl],C[sl],mix[sl]
                both=c>abs(b)
                out.append(dict(method=name,frame=f,quartets=len(u),mass=u.mean(),bias=b.mean(),
                    mean_abs_bias=abs(b).mean(),contrast=m.mean(),median_contrast=np.median(m),
                    positive=(m>0).mean(),positive_both=(c.min(-1)>0).mean(),
                    always_first=(b>abs(c)).mean(),always_second=(-b>abs(c)).mean(),
                    paired=both.mean(),all_four=both.all(-1).mean(),reversed=(-c>abs(b)).mean(),
                    avg_conditional=(.5/(1+np.exp(-d[sl,...,0]))+.5/(1+np.exp(d[sl,...,1]))).mean()))
                if f=='all' and name in ('raw@8','az@8','feedback@8','early@8','raw@9','raw@10'):
                    print(name, *(f'{k}={out[-1][k]:.4f}' for k in ('mass','bias','contrast','positive','positive_both','paired','reversed')))
    pairs=list(csv.DictReader(open('results/be-pairs.csv')))
    for row,q in zip(out[::5],pairs,strict=True):
        assert q['method']==row['method'] and np.isclose(100*row['paired'],float(q['pair_forced2'])) and np.isclose(100*row['all_four'],float(q['four_forced2']))
    assert all(abs(q['paired']+q['always_first']+q['always_second']+q['reversed']-1)<1e-10 for q in out)
    write('results/bk-pairing.csv',out)
if __name__=='__main__':result()
