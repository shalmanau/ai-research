"""Independent checks for ae_bound.md. CPU, small synthetic matrices, no downloads."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
from pathlib import Path
import sys
import math
import numpy as np
from scipy.special import gammaln
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"cortex"))
from propagate import spread


def coefficient(u,v,w,rho):
    """E[x_1 y_1 / (||x|| ||y||)] in aligned coordinates, w matched entries."""
    lu = lambda k: math.exp(gammaln((k+1)/2)-gammaln((k+2)/2))/math.sqrt(2)
    total = term = 1.
    for j in range(500):
        term *= rho**2*(1+w/2+j)*(.5+j)**2/((1+u/2+j)*(1+v/2+j)*(1+j))
        total += term
        if term < 1e-14:
            break
    return rho*lu(u)*lu(v)*total


def mean_check(rng):
    for u,v,w,rho in [(4,4,4,.85),(15,18,7,.7),(7,5,3,.3)]:
        vals = []
        for _ in range(40):
            x = rng.standard_normal((4096,u))
            y = rng.standard_normal((4096,v))
            y[:,:w] = rho*x[:,:w]+math.sqrt(1-rho**2)*y[:,:w]
            x /= np.linalg.norm(x,axis=1,keepdims=True)
            y /= np.linalg.norm(y,axis=1,keepdims=True)
            vals.extend((x[:,:w]*y[:,:w]).mean(1))
        obs, se = np.mean(vals), np.std(vals,ddof=1)/math.sqrt(len(vals))
        expected = coefficient(u,v,w,rho)
        lower = rho/math.sqrt((u+1)*(v+1))
        assert abs(obs-expected)<6*se and expected>=lower
        print(f"u={u} v={v} w={w} rho={rho} mean={obs:.7f} se={se:.7f} formula={expected:.7f} lower={lower:.7f}")


def bounds(n,d,m,T,rho,traces,alpha=.01,beta=.8):
    D = (m-1)*d*d
    t = math.log(2*(3*n*n+n)/alpha)
    p = math.exp(-D*(beta**2-1-math.log(beta**2))/2)
    error = 2*n*T*p + (3*n*n+n)*math.exp(-t)
    signal = rho*d*abs(traces.sum()-traces).min()/(m*d*d+1)
    lower = signal-2*p-2*math.sqrt((1+rho)*t/(T*beta*beta*D))
    upper = 1/math.sqrt(T*(m-2))+math.sqrt(2*t/(T*beta*beta*D))
    upper += (1+2*math.sqrt(t/(T*d*d))+2*t/(T*d*d))/(beta*beta*(m-1))
    return signal,lower,upper,error


def orthogonal(rng,n,d):
    a = rng.standard_normal((n,d,d))
    left,_,right = np.linalg.svd(a)
    return left@right


def sample_graphs(rng,n,d,T,rho,truth,Q):
    def symmetric():
        u,v = np.triu_indices(n,1)
        w = np.zeros((n,n,d,d))
        w[u,v] = rng.standard_normal((len(u),d,d))
        w[v,u] = w[u,v].swapaxes(-1,-2)
        return w
    A,B = [],[]
    inv = truth.argsort()
    for _ in range(T):
        a = symmetric()
        b = rho*a + math.sqrt(1-rho**2)*symmetric()
        b = Q[:,None].swapaxes(-1,-2)@b@Q[None]
        A.append(a)
        B.append(b[inv][:,inv])
    return A,B


def check_case(rng,n,m,correct,T,d=4,rho=.90,require_bound=False):
    base = np.arange(n)
    truth, Q = rng.permutation(n),orthogonal(rng,n,d)
    i = rng.permutation(n)
    S = i[:m]
    psi = S.copy()
    # Among wrong seeds include swapped pairs and targets outside the source set.
    wrong = m-correct
    assert wrong%2==0 and n-m>=wrong//2
    pairs = 2*((wrong//2)//2)
    psi[correct:correct+pairs] = psi[correct:correct+pairs].reshape(-1,2)[:,::-1].ravel()
    psi[correct+pairs:] = i[m:m+wrong-pairs]
    assert len(set(psi)) == m and (psi == S).sum() == correct
    indices = truth[psi]
    V = orthogonal(rng,m,d)
    V[:correct] = Q[S[:correct]]
    A,B = sample_graphs(rng,n,d,T,rho,truth,Q)
    for mode in ("coherent","global_flip","split","random"):
        estimated = V.copy()
        if mode=="global_flip":
            estimated *= -1
        if mode=="split":
            estimated[:correct//2] *= -1
        if mode=="random":
            estimated = orthogonal(rng,m,d)
        score,blocks = spread(A,B,S,indices,estimated)
        if mode=="coherent":
            baseline=score.copy()
        if mode=="global_flip":
            np.testing.assert_array_equal(score,baseline)
        traces = np.zeros(n)
        traces[S[psi==S]]=(Q[S[psi==S]]*estimated[psi==S]).sum((1,2))
        gamma,lo,hi,err = bounds(n,d,m,T,rho,traces)
        # Re-evaluate random candidates directly in FP64, including a transposed shared edge.
        for r,h in [(int(psi[correct]), int(S[correct])),(int(S[0]),int(S[0])),(3,3),(7,15),(9,14)]:
            c = np.zeros((d,d))
            for x,y in zip(A,B):
                a,b = x[r,S], y[truth[h],indices]
                c += sum(u@o@v.T for u,o,v in zip(a,estimated,b))/(np.linalg.norm(a)*np.linalg.norm(b)*T)
            np.testing.assert_allclose(c,blocks[r,truth[h]],rtol=3e-6,atol=2e-7)
            np.testing.assert_allclose(np.linalg.svd(c,compute_uv=False).sum(),score[r,truth[h]],atol=2e-6)
        pred=linear_sum_assignment(-score)[1]
        hits=(pred==truth).sum()
        actual=score[base,truth]
        scores=score.copy()
        scores[base,truth]=-np.inf
        gap = (actual-scores.max(1)).min()
        if lo > hi and err < .01:
            assert hits == n and gap>0 and actual.min()>=lo and scores.max()<=hi
        if mode=="coherent" and require_bound:
            assert lo > hi and err < .01
        print(f"n={n} m={m} correct={correct} T={T} d={d} rho={rho} {mode:11s} "
              f"signal={gamma:.4f} bound=({lo:.4f},{hi:.4f}) failure_bound={err:.6f} "
              f"seen=({actual.min():.4f},{scores.max():.4f}) min_gap={gap:.4f} recovered={hits}/{n}")


if __name__=="__main__":
    rng=np.random.default_rng(312031)
    mean_check(rng)
    check_case(rng,64,48,32,8,require_bound=True)
    check_case(rng,240,32,16,2)
