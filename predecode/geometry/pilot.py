"""The first J trials use only official training partitions."""
from corpora import *
from correspond import *
def views(name):
    if name=='har':
        x,y,s=array(name,'train')
        rng=np.random.default_rng(572)
        u=rng.permutation(np.unique(s))
        return x[np.isin(s,u[:11])],x[np.isin(s,u[11:16])],x[np.isin(s,u[16:])]
    x=array(name,'train')[0]
    if x.ndim==4:x=x.mean(-1)
    if x.shape[1]==28:x=np.pad(x,((0,0),(2,2),(2,2)))
    if x.shape[1]==32:x=x.reshape(-1,16,2,16,2).mean((2,4))
    x=x.reshape(len(x),-1)
    perm=np.random.default_rng(572).permutation(len(x))
    return x[perm[:3000]],x[perm[3000:5000]],x[perm[5000:6000]]
def pilot(name):
    t0=time.monotonic();R,S,T=views(name)
    u=np.random.default_rng(9553).permutation(S.shape[1])
    K,H=corr(R),corr(S[:,u])
    scores=[]
    for variant in ('raw','mid','fine','coarse','both','joint'):
        arr=[]
        for i,p in algo(K,H,variant,20,True):
            if i in (0,1,3,6,10,15,20):
                v,m=assess(p,u);arr.append([round(100*v,2),round(100*m,2)])
                scores.append([name,variant,i,v,m])
        print(name,variant,arr,round(time.monotonic()-t0,1),flush=True)
    return scores
if __name__=='__main__':
    import csv
    rows=[]
    for z in sys.argv[1:]:
        rows+=pilot(z)
        with open('results/covdev.csv','w') as f:
            w=csv.writer(f);w.writerow(['source','variant','step','argmax','match']);w.writerows(rows)
