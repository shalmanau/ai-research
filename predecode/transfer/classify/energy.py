"""Unlabelled analysis of coarse reconstruction, independent of all trained predictors."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
from pathlib import Path
import math,csv,itertools,numpy as np,sys,json
from scipy.optimize import linear_sum_assignment
OUT=Path('results/classify');OUT.mkdir(parents=True,exist_ok=True)
SIZES=(1,4,16,64,128)

def read_inputs(task):
    # Same immutable splits and deterministic reference subset as the standalone training script.
    from run import speech_data,patches
    if task=='speech':
        train,_,cal,*_=speech_data()
        ix=np.random.default_rng(1147).permutation(len(train))[:4096]
        return train[ix].numpy(),cal.numpy()
    p=Path('../cache/geometry')/(task+'-train.npz')
    if not p.exists():
        from run import image_file
        pool=image_file(task,'train')[0]
    else:
        with np.load(p) as raw:pool=raw['x']
    order=np.random.default_rng(6145).permutation(len(pool))
    cal=order[:2048];train=order[2048:]
    ix=np.random.default_rng(1147).permutation(len(train))[:4096]
    return (patches(pool[train[ix]]).numpy().astype('float32')/127.5-1,
            patches(pool[cal]).numpy().astype('float32')/127.5-1)

def energies(x):
    channels=x.shape[-1]
    n=x.shape[1];L=n.bit_length()-1
    energy=np.zeros(n)
    for start in range(0,len(x),128):
        v=x[start:start+128].astype(float)
        for j in range(L):
            p=v.reshape(len(v),-1,2,1<<j,channels)
            a=p[:,:,0].copy();b=p[:,:,1].copy()
            p[:,:,0]=(a+b)/2;p[:,:,1]=(a-b)/2
        energy+=np.square(v).sum((0,2))
    E=energy/(len(x)*channels)
    assert np.isclose(E.sum(),np.square(x,dtype=float).mean(),atol=1e-10)
    sums=E.copy()
    for j in range(L):
        p=sums.reshape(-1,2,1<<j)
        p[:,1]+=p[:,0]
    D=E.sum()-sums[::-1]
    D[0]=0
    return E,D

def costs(x):
    L=x.shape[1].bit_length()-1
    buf=[]
    for i in range(0,len(x),128):
        v=x[i:i+128].astype(float)
        arr=[]
        for j in range(L):
            p=v.reshape(len(v),-1,2,1<<j,v.shape[-1])
            arr.append(np.square(p[:,:,0]-p[:,:,1]).mean((1,2)))
        buf.append(np.stack(arr,1))
    return np.concatenate(buf)

def brute_average(x,mask):
    active=np.arange(x.shape[1])
    ids=active&~mask
    err=0.
    for raw in np.unique(ids):
        z=x[:,ids==raw].astype(float)
        err+=np.square(z-z.mean(1,keepdims=True)).sum()
    return err/x.size

def objective(D,order):
    mask=0;total=0.
    for j in order[:-1]:
        mask|=1<<j
        total+=D[mask]
    return total

def best_sequence(D):
    L=len(D).bit_length()-1
    dp=[(0.,())]
    for mask in range(1,len(D)):
        amount=D[mask] if mask<len(D)-1 else 0.
        dp.append(min((dp[mask^(1<<j)][0]+amount,dp[mask^(1<<j)][1]+(j,)) for j in range(L) if (mask>>j)&1))
    return dp[-1]

def tests():
    rng=np.random.default_rng(54869)
    total=0
    for L in range(1,7):
        x=rng.normal(size=(5,1<<L,2))
        E,D=energies(x)
        for mask,pred in enumerate(D):
            assert abs(brute_average(x,mask)-pred)<1e-10
            total+=1
        exact,_=best_sequence(D)
        assert np.isclose(exact,min(objective(D,o) for o in itertools.permutations(range(L))))
    # Strictly ordered singleton scores, but an inferior sequence of later merges.
    x=np.arange(8)
    f=lambda A:np.array([(-1.)**int(v&A).bit_count() for v in x])
    obs=(2*f(3)+np.sqrt(3)*f(4)+f(1))[None,:,None]
    E,D=energies(obs)
    assert np.allclose(D[[1,2,4]],[5,4,3])
    assert np.isclose(objective(D,(2,1,0)),10.) and np.isclose(best_sequence(D)[0],9.)
    print('independent subset checks',total,'counterexample 10 vs 9',flush=True)

def write(rows,file):
    with (OUT/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def orderstring(order):return ' '.join(map(str,order))
def analyze(task):
    print(task,flush=True)
    ref,cal=read_inputs(task)
    n=ref.shape[1];L=n.bit_length()-1
    E,D=energies(ref)
    source=costs(ref).mean(0)
    cues=source.mean(1)
    assert np.allclose(cues,D[1<<np.arange(L)]*4,atol=1e-10)
    rank=tuple(map(int,np.argsort(cues)))
    opt,plan=best_sequence(D)
    asc=tuple(range(L))
    candidates=dict(estimated=rank,optimum=plan,ascending=asc,descending=asc[::-1])
    if L==8:candidates['morton']=tuple(v for j in range(4) for v in (j,j+4))
    all_orders=list(itertools.permutations(asc))
    objectives=np.array([objective(D,o) for o in all_orders])
    assert np.isclose(objectives.min(),opt)
    # Exhaustively check hidden-relabeling covariance of the strict reference scores.
    assert len(set(cues))==L
    for h in all_orders:
        estimated=np.argsort(cues[list(h)])
        assert tuple(h[j] for j in estimated)==rank
    rows=[]
    for label,order in candidates.items():
        score=objective(D,order)
        rows.append(dict(task=task,method=label,order=orderstring(order),risk=score,optimum=opt,
                 ratio=score/opt,position=int(1+(objectives<score-1e-12).sum()),permutations=len(objectives),
                 avg_random=objectives.mean(),max_risk=objectives.max(),ref_size=len(ref),cal_size=len(cal)))
    print('estimated',rank,'optimum',plan,'ratio',round(rows[0]['ratio'],6),'rank',rows[0]['position'],'of',len(all_orders),flush=True)
    # Disjoint calibration draws, only coordinates (no labels or predicted probabilities).
    C=costs(cal)
    hidden=np.random.default_rng(21447).permutation(L)
    rng=np.random.default_rng(63154)
    draws=1024
    stability=[]
    for ncal in SIZES:
        exact=[];profile=[];ties=0
        for b in range(draws):
            sample=C[rng.choice(len(C),ncal,replace=False)].mean(0)[hidden]
            cost=sample.mean(1)
            if len(np.unique(cost))<L:ties+=1
            q=np.argsort(cost,kind='stable')
            exact.append(tuple(hidden[q])==rank)
            delta=np.log(source+1e-6)[:,None]-np.log(sample+1e-6)[None]
            _,indices=linear_sum_assignment(np.mean(delta**2,axis=-1))
            profile.append(tuple(hidden[indices])==asc)
        stability.append(dict(task=task,examples=ncal,draws=draws,exact_mean=100*np.mean(exact),
                              exact_profile=100*np.mean(profile),ties=ties))
    np.savez_compressed(OUT/(task+'_energy.npz'),energies=E,distortion=D,profile=source,bit_mse=cues)
    write(rows,task+'_energy.csv');write(stability,task+'_recovery.csv')
    return rows,stability

if __name__=='__main__':
    tests()
    if 'tests' not in sys.argv:
        rows=[];stability=[]
        for name in sys.argv[1:] or ('fashion','cifar','svhn','speech'):
            a,b=analyze(name);rows.extend(a);stability.extend(b)
        write(rows,'energy.csv');write(stability,'recovery.csv')
