"""Estimate a global axis permutation from directed pair energies, without labels."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
from pathlib import Path
import math,csv,itertools,numpy as np,sys,json
from scipy.optimize import linear_sum_assignment
from energy import OUT,read_inputs,costs,SIZES,write

def blocks(x,j):
    b,n,c=x.shape
    p=x.reshape(b,-1,2,1<<j,c)
    return np.concatenate([p[:,:,0],p[:,:,1]],axis=-1).reshape(len(x),n//2,2*c)

def moment(x,j):
    points=blocks(x,j).astype(float)
    arr=np.ones((len(x),points.shape[1],1+points.shape[-1]))
    arr[:,:,:-1]=points
    return (arr.transpose(0,2,1)@arr)/points.shape[1]

def estimate(x):
    L=x.shape[1].bit_length()-1;c=x.shape[2]
    mats=np.zeros((L,2*c+1,2*c+1))
    for j in range(L):
        for i in range(0,len(x),128):
            mats[j]+=moment(x[i:i+128],j).sum(0)
    return mats/len(x)

def precision(mats,symmetric):
    width=mats.shape[-1]-1;c=width//2
    if symmetric:
        ix=np.r_[np.arange(c,2*c),np.arange(c),2*c]
        mats=.5*(mats+mats[:,ix][:,:,ix])
    mean=mats[:,:-1,-1]
    sigma=mats[:,:-1,:-1]-mean[:,:,None]*mean[:,None,:]
    output=[]
    scale=1e-3*max(np.trace(sigma,axis1=-2,axis2=-1).mean()/width,1e-12)
    for mu,S in zip(mean,sigma):
        Q=S+scale*np.eye(width)
        assert np.linalg.eigvalsh(Q).min()>0
        aug=np.column_stack([np.eye(width),-mu])
        output.append(aug.T@np.linalg.solve(Q,aug))
    return np.stack(output)

def sample_scores(x,prior):
    # Rows of the cost matrix are reference axes. Columns are observed axes.
    L=len(prior)
    out=np.empty((3,len(x),L,L))
    forward=precision(prior,False)
    c=x.shape[-1]
    ix=np.r_[np.arange(c,2*c),np.arange(c),2*c]
    p=np.stack([forward,precision(prior,True),forward[:,ix][:,:,ix]])
    parts=p.reshape(3*L,-1)
    for j in range(L):
        for i in range(0,len(x),128):
            z=moment(x[i:i+128],j)
            scores=z.reshape(len(z),-1)@parts.T
            out[:,i:i+len(z),:,j]=scores.reshape(len(z),3,L).transpose(1,0,2)
    return out

def assignment(C):
    ix,cc=linear_sum_assignment(C)
    assert np.array_equal(ix,np.arange(len(C)))
    return cc

def minimum_gap(C):
    # Equivalent to minimum mean cycle weight by permutation decomposition.
    L=len(C);a=np.arange(L)
    p=np.array(list(itertools.permutations(a)))[1:]
    return float(np.min((C[a,p].sum(1)-np.trace(C))/(p!=a).sum(1)))

def check_gaussian(prior,query,scores):
    width=prior.shape[-1]-1
    mu=prior[:,:-1,-1];nu=query[:,:-1,-1]
    sigma=prior[:,:-1,:-1]-mu[:,:,None]*mu[:,None,:]
    tau=query[:,:-1,:-1]-nu[:,:,None]*nu[:,None,:]
    scale=1e-3*max(np.trace(sigma,axis1=-2,axis2=-1).mean()/width,1e-12)
    Q=sigma+scale*np.eye(width)
    T=tau+scale*np.eye(width)
    K=np.empty_like(scores)
    for a,S in enumerate(Q):
        for b,V in enumerate(T):
            z=nu[b]-mu[a]
            div=np.trace(np.linalg.solve(S,V))+z@np.linalg.solve(S,z)-width
            K[a,b]=div+np.linalg.slogdet(S)[1]-np.linalg.slogdet(V)[1]
    assert K.min()>-1e-8
    rows=scale*np.trace(np.linalg.inv(Q),axis1=-2,axis2=-1)+np.linalg.slogdet(Q)[1]
    cols=-np.linalg.slogdet(T)[1]-width
    assert np.allclose(K,scores+rows[:,None]+cols[None,:],atol=1e-9)
    assert np.array_equal(assignment(K),assignment(scores))
    return K

def orientation_probability(Cplus,Cminus,hidden):
    a=assignment(np.minimum(Cplus,Cminus))
    order=hidden[a]==np.arange(len(hidden))
    difference=(Cplus-Cminus)[np.arange(len(hidden)),a]
    confidence=(difference< -1e-10).astype(float)+.5*(np.abs(difference)<=1e-10)
    return (np.all(order),np.prod(order*confidence),np.mean(order*confidence),np.sum(np.abs(difference)<=1e-10))

def inversion_test(plus,minus,hidden):
    theory=orientation_probability(plus,minus,hidden)
    n=len(hidden)
    scores=[]
    for mask in range(1<<n):
        choices=(mask>>np.arange(n))&1
        obs=choices[hidden]
        fwd=np.where(obs[None],minus,plus)
        rev=np.where(obs[None],plus,minus)
        a=assignment(np.minimum(fwd,rev))
        orientation=((fwd-rev)[np.arange(n),a]>1e-10).astype(int)
        order=hidden[a]==np.arange(n)
        both=order&(choices==orientation)
        scores.append([order.all(),both.all(),both.mean()])
    assert np.allclose(theory[:3],np.mean(scores,0))

def exact_tests():
    g=np.random.default_rng(952103)
    checked=0
    for L in range(2,7):
        c=3
        X=g.normal(size=(15,1<<L,c))
        ref=estimate(X)
        S=sample_scores(X,ref)
        P=precision(ref,False)
        for a in range(L):
            for b in range(L):
                z=blocks(X,b)
                z=np.concatenate((z,np.ones((*z.shape[:2],1))),2)
                score=np.einsum('npi,ij,npj->np',z,P[a],z).mean(1)
                assert np.allclose(score,S[0,:,a,b],atol=1e-10)
        hidden=g.permutation(L)
        inversion_test(S[0].mean(0)[:,hidden],S[2].mean(0)[:,hidden],hidden)
        inversion_test(S[0,0][:,hidden],S[2,0][:,hidden],hidden)
        inversion_test(S[1,0][:,hidden],S[1,0][:,hidden],hidden)
        permute=np.arange(1<<L)
        gather=sum(((permute>>j)&1)<<i for j,i in enumerate(hidden))
        # Explicitly compare data with all bit inversions against reversing the named columns.
        mask=int(g.integers(1<<L))
        flipped=sample_scores(X[:2,gather^mask],ref)
        sign=(mask>>hidden)&1
        assert np.allclose(flipped[0],np.where(sign[None,None,:],S[2,:2][:,:,hidden],S[0,:2][:,:,hidden]))
        C=S[0].mean(0)
        K=check_gaussian(ref,ref,C)
        assert np.allclose(K.diagonal(),0.,atol=1e-8)
        check_gaussian(ref,estimate(X[:1]),S[0,0])
        cols=assignment(C)
        assert minimum_gap(C)>0 and np.array_equal(cols,np.arange(L))
        baseline=assignment(S[0,0])
        coords=np.arange(1<<L)
        for perm in itertools.permutations(range(L)):
            pi=np.array(perm)
            assert np.array_equal(pi[assignment(S[0,0][:,pi])],baseline)
            assert np.array_equal(pi[assignment(C[:,pi])],np.arange(L))
            gather=sum(((coords>>j)&1)<<i for j,i in enumerate(perm))
            if checked%31==0:
                actual=sample_scores(X[:2,gather],ref)
                assert np.allclose(actual,S[:,:2,:][:,:,:,pi],atol=1e-10)
            checked+=1
        # Independently enumerate the assignment problem, including nonidentity optima.
        for A in [C,S[0,0],g.normal(size=(L,L))]:
            best=min(sum(A[i,j] for i,j in enumerate(p)) for p in itertools.permutations(range(L)))
            assert np.isclose(A[np.arange(L),assignment(A)].sum(),best)
            assert (minimum_gap(A)>0)==np.array_equal(assignment(A),np.arange(L))
    print('independent directed-pair checks',checked,'hidden permutations',flush=True)

def analyze(task):
    print(task,flush=True)
    ref,cal=read_inputs(task)
    n=ref.shape[1];L=n.bit_length()-1
    hidden=np.random.default_rng(21447).permutation(L)
    prior=estimate(ref)
    energies=sample_scores(cal,prior)
    source=costs(ref).mean(0)
    raw=costs(cal)
    guards=[]
    for name,e in zip(('directed','symmetric'),energies):
        C=e.mean(0)
        gap=minimum_gap(C)
        guards.append(dict(task=task,method=name,mean_gap=gap,normalized_gap=gap/np.diag(C).mean(),
                           exact=np.array_equal(assignment(C),np.arange(L))))
    print('estimated minimum mean cycle cost',[(r['method'],round(r['mean_gap'],6)) for r in guards],flush=True)
    rng=np.random.default_rng(63154)
    draws=1024
    outputs={}
    identity=np.arange(L)
    known_order=np.argsort(source.mean(1),kind='stable')
    result=[];signed=[]
    for ncal in SIZES:
        inverse=[]
        observed={k:[] for k in ('mse','profile','directed','symmetric')}
        for r in range(draws):
            idx=rng.choice(len(cal),ncal,replace=False)
            query=raw[idx].mean(0)[hidden]
            sorted_obs=np.argsort(query.mean(1),kind='stable')
            observed['mse'].append(hidden[sorted_obs[np.argsort(known_order)]])
            delta=np.log(source+1e-6)[:,None]-np.log(query+1e-6)[None]
            observed['profile'].append(hidden[assignment(np.mean(delta**2,axis=-1))])
            avg=energies[:,idx].mean(1)
            inverse.append(orientation_probability(avg[0][:,hidden],avg[2][:,hidden],hidden))
            for name,A in zip(('directed','symmetric'),avg):
                observed[name].append(hidden[assignment(A[:,hidden])])
        order_prob,success,axis_prob,ties=np.mean(inverse,0)
        signed.append(dict(task=task,examples=ncal,draws=draws,order_pct=100*order_prob,full_pct=100*success,
                           individual_pct=100*axis_prob,avg_ties=ties,unordered_bound_pct=100/(2**L)))
        outputs[f'signed_{ncal}']=np.asarray(inverse)
        for method,values in observed.items():
            a=np.stack(values)
            assert np.array_equal(np.sort(a,axis=1),np.broadcast_to(identity,a.shape))
            outputs[f'{method}_{ncal}']=a.astype(np.uint8)
            correct=identity==a
            exact=100*np.all(correct,axis=1).mean()
            row=dict(task=task,examples=ncal,draws=draws,method=method,exact=exact,axes=100*correct.mean())
            if method in ('mse','profile'):
                path=OUT/(task+'_recovery.csv')
                if path.exists():
                    with path.open() as f:known=next(r for r in csv.DictReader(f) if int(r['examples'])==ncal)
                    assert np.isclose(exact,float(known['exact_mean' if method=='mse' else 'exact_profile']))
            result.append(row)
        print(ncal,'signed',round(success*100,3),' '.join(f"{r['method']}={r['exact']:.2f}" for r in result[-4:]),flush=True)
    np.savez_compressed(OUT/(task+'_directed.npz'),prior=prior,heldout=energies,hidden=hidden,**outputs)
    write(result,task+'_directed.csv')
    return result,guards,signed

if __name__=='__main__':
    exact_tests()
    if 'tests' not in sys.argv:
        rows=[];guards=[];signed=[]
        for task in sys.argv[1:] or ('fashion','cifar','svhn','speech'):
            a,b,c=analyze(task);rows.extend(a);guards.extend(b);signed.extend(c)
        write(rows,'directed.csv');write(guards,'assignment_gaps.csv');write(signed,'inversions.csv')
