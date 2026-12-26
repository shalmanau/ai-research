"""CX. Stress the assumed grouping using real cached activation statistics. See 73.md."""
from recover import get,summarize,hidden_transform,blind,rot,change_basis,write
from scipy.optimize import linear_sum_assignment
import numpy as np,time,itertools

def matrix_groups(m,d):
    n=len(m)//d
    return m.reshape(n,d,n,d).transpose(0,2,1,3)
def bound(m,d):
    # nearest block permutation with arbitrary orthogonal blocks, Frobenius norm
    w=np.linalg.svd(matrix_groups(m.astype('d'),d),compute_uv=False).sum(2)
    a,b=linear_sum_assignment(w,maximize=True)
    return float(np.sqrt(max(0.,2.-2*w[a,b].sum()/len(m))))
def check():
    rng=np.random.default_rng(815)
    m=np.linalg.qr(rng.standard_normal((6,6)))[0]
    q=matrix_groups(m,2);minimum=1.e6
    for pi in itertools.permutations(range(3)):
        u,s,v=np.linalg.svd(q[np.arange(3),list(pi)])
        direct=np.zeros_like(q)
        direct[np.arange(3),list(pi)]=u@v
        minimum=min(minimum,np.linalg.norm(q-direct)/np.sqrt(6.))
    assert np.isclose(minimum,bound(m,2),atol=1.e-8)
    print('oracle checks',bound(m,2),minimum,flush=True)
def run(tag,k,condition,d,seed):
    start=time.monotonic();rng=np.random.default_rng(seed)
    x,y=(get(tag,ds,k,48) for ds in ('wiki','sber'))
    D=x.shape[-1];n=D//d;assert n*d==D==y.shape[-1]
    eye=np.eye(D);labels=np.arange(n)
    if condition=='common':
        new=rng.permutation(D)
        x=x[...,new];y=y[...,new]
    p=rng.permutation(n);q=rot(n,d,rng)
    if condition=='same':
        p=labels;q=np.repeat(np.eye(d,dtype='f')[None],n,0)
    y=hidden_transform(y,p,q)
    z=change_basis(eye,p,q)
    if condition=='split':
        order=rng.permutation(D)
        y=y[...,order];z=z[:,order]
    obs=[]
    def record(step,indices,pi,nxt,*_):
        obs.append((len(indices),int((p[pi[indices]]==indices).sum()),int((p[pi]==labels).sum()),int((p[nxt]==labels).sum())))
    h,u=blind(summarize(x,d),summarize(y,d),d,record)
    actual=change_basis(z,h,u.swapaxes(1,2))
    err=np.linalg.norm(actual-eye)/np.sqrt(D)
    if condition=='split':
        lower=bound(z,d)
        assert err+1.e-5>=lower
    else:
        lower=0.
        if (p[h]==labels).all():assert np.isclose(err,np.linalg.norm(q[h]-u)/np.sqrt(D),atol=1.e-5)
    row=dict(model=tag,layer=k,case=condition,seed=seed,group_size=d,count=n,
             num_stages=len(obs),start_pool=obs[0][0],good_anchors=obs[0][1] if condition!='split' else '',
             initial=obs[0][2] if condition!='split' else '',round1=obs[0][3] if condition!='split' else '',
             correct=int((p[h]==labels).sum()) if condition!='split' else '',
             fro_err=float(err),min_possible=lower,seconds=round(time.monotonic()-start,3))
    print(tag,condition,d,seed,'match',row['initial'],row['correct'],'/',n,'error',round(err,4),round(lower,4),row['seconds'],flush=True)
    return row
if __name__=='__main__':
    import csv,sys
    check();rows=[]
    if '--continue' in sys.argv:
        rows=list(csv.DictReader(open('results/cx-structure.csv')))
    prior={(r['model'],r['case'],int(r['group_size']),int(r['seed'])) for r in rows}
    assert len(prior)==len(rows)
    cases=[(z,4,162714) for z in ('same','regular','split')]+[('common',4,seed) for seed in range(162714,162717)]
    cases+=[('regular',d,162714) for d in (8,16,32,64)]
    for case in cases:
        for tag,k in [('q05',12),('sm',16)]:
            if (tag,*case) in prior:continue
            rows.append(run(tag,k,*case))
            write(rows,'results/cx-structure.csv')
