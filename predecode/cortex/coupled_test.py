from match import *
from coupled import *
def experiment(tag,k,lang,n,seed=334991,configs=None,trial=0):
    a=preproc(get(tag,'wiki',k,n)); b=preproc(get(tag,lang,k,n))
    D=a.shape[1];r=np.random.default_rng(seed);perm=r.permutation(D)
    direction=np.sign(r.standard_normal(D)).astype('f')
    b=b[:,perm]*direction[None]
    K,H=corr(a),corr(b)
    am,bm=a.mean(0),b.mean(0)
    configs=configs or [('random','mid'),('eig','mid'),('random','late'),('random','all'),('mean','mid'),('random','fine')]
    for init,phase in configs:
        t0=time.monotonic()
        for i,p,x in iteration(K,H,init,phase,seed=19824+trial,ma=am,mb=bm):
            if i not in (0,1,2,4,6,8,12,16,20,24):continue
            pi,s=sol(p,x,am,bm)
            ok=(perm[pi]==np.arange(D))
            signs=(s==direction[pi])
            record=dict(model=tag,k=k,lang=lang,n=n,seed=seed,trial=trial,init=init,phase=phase,step=i,width=D,
                correct=int(ok.sum()),complete=int((ok&signs).sum()),opposite=int((ok&~signs).sum()))
            print(tag,lang,n,init,phase,i,int(ok.sum()),int((ok&signs).sum()),round(time.monotonic()-t0,1),flush=True)
            yield record
def save(rec,tag):
    with open('results/coupled-'+tag+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rec[0]);w.writeheader();w.writerows(rec)
if __name__=='__main__':
    rows=[]
    for row in experiment('q05',12,'sber',48):
        rows.append(row);save(rows,'dev')
