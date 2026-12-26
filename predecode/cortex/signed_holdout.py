from signed import *
def once(tag,k,lang,n,seed=334991):
    a,b,p,q=signed_pair(tag,k,lang,n,seed)
    t0=time.monotonic();A,B=build(a,b)
    am,bm=a.mean(0),b.mean(0)
    # The candidate is constructed without choosing a global direction until the end.
    pi,s=tryphase(A,B,np.ones_like(am),np.ones_like(bm),'abs',2)
    a0=[normalize(zerodiag(abs(K))) for K in A[1:]]
    b0=[normalize(zerodiag(abs(K))) for K in B[1:]]
    base=pi.copy()
    for _ in range(8):
        v=sum(u@w[:,base].T for u,w in zip(a0,b0))
        v=mapping(v)
        if np.array_equal(v,base):break
        base=v
    s0=signed_sync(A,B,base,am,bm)
    first_sign=s*(-1 if (s*am*bm[pi]).sum()<0 else 1)
    methods={'first':(pi,first_sign),'unsigned':(base,s0),'signed':repair(A,B,am,bm,pi,s)}
    for method,(sol,v) in methods.items():
        hit=p[sol]==np.arange(len(p))
        ok=hit&(q[sol]==v)
        assert np.allclose((b[:,sol]*v)[0:3,ok],preproc(get(tag,lang,k,n))[0:3,ok])
        row=dict(model=tag,k=k,target=lang,blocks=n,seed=seed,method=method,channels=len(p),
                 assigned=int(hit.sum()),complete=int(ok.sum()),wrong_sign=int((hit&~ok).sum()))
        print(row,'seconds',round(time.monotonic()-t0,1),flush=True)
        yield row
def main():
    rows=[]
    for n in (48,24,12):
        for tag,k,lang in [('sm',16,'news'),('sm',16,'sber'),('q05',12,'news'),('q05',4,'sber'),('q05',20,'sber'),('q05',12,'sber')]:
            rows.extend(once(tag,k,lang,n))
            with open('results/signed-checks.csv','w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
