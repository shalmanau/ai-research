"""Which part of the unidirectional first-token message is tied to time and which to word identity?"""
from counter import signal
from llama import *
import itertools,csv
class Sender(Llama):
    def __init__(self,dev='cpu'):
        from safetensors import safe_open
        self.dev=dev;self.dtype=t.float32;self.w={}
        with safe_open(get('llama','model.safetensors'),framework='pt',device='cpu') as fo:
            for k in fo.keys():
                if k=='model.embed_tokens.weight':self.E=fo.get_tensor(k)
                if k.startswith('model.layers.layers.') and 'q_proj' not in k:
                    self.w[k]=fo.get_tensor(k).to(device=dev,dtype=self.dtype)
    def send(self,ids,L=10):
        ids=t.as_tensor(ids,dtype=t.long,device='cpu')
        x=self.E[ids].to(self.dev,t.float32)
        kv,_=signal(self,x,L)
        return kv.reshape(len(ids),L,2,2,3,128).flatten(2,4).cpu().numpy()
def pool(n=64,nq=256):
    train=np.random.default_rng(151773).choice(128000,n,replace=False)
    initial=np.random.default_rng(32858).choice(128000,64,replace=False)
    raw=np.random.default_rng(896211).choice(np.setdiff1d(np.arange(128000),initial),nq,replace=False)
    test=raw[~np.isin(raw,train)]
    return train,test
def weighting(x,kind):
    if kind=='raw':return np.ones((x.shape[2],1),'d')
    if kind=='balanced':return np.sqrt((x*x).mean((0,1,3)))[:,None].clip(min=1.e-6)
    raise KeyError(kind)
def compress(center,groups):
    return np.concatenate([np.repeat(a.mean(0,keepdims=True),len(a),axis=0)
                       for a in np.split(center,groups)])
def segmentation(x,count):
    assert 1<=count<=len(x)
    best=min((float(((x-compress(x,cuts))**2).sum()),cuts) for cuts in itertools.combinations(range(1,len(x)),count-1))
    return best[1]
def labels(cuts,L):
    return np.cumsum(np.isin(np.arange(L),cuts))
def readout(A,B):
    mean=A.mean(0)
    # Accuracy of a nearest-prototype classifier on entirely different initial token IDs.
    dist2=((B[:,:,None]-mean[None,None])**2).sum((3,4))
    return (dist2.argmin(-1)==np.arange(len(mean))).mean(0)
def measure(train,test):
    train=train.astype('d');test=test.astype('d')
    mean=train.mean(0);run={}
    rows=[]
    for metric in ('balanced','raw'):
        scale=weighting(train,metric)
        x=mean/scale;y=test/scale
        allvar=((y-x.mean(0))**2).mean()
        timevar=((x-x.mean(0))**2).mean()
        energy=(y*y).mean()
        noise=((y-x)**2).mean()
        S=np.linalg.svd((x-x.mean(0)).reshape(len(x),-1),compute_uv=False)
        U,d,V=np.linalg.svd((x-x.mean(0)).reshape(len(x),-1),full_matrices=False)
        assert np.allclose(S,d)
        for key in [str(j) for j in range(1,len(x)+1)]+['last','penult']:
            cuts=(len(x)-1,) if key=='last' else (len(x)-2,) if key=='penult' else segmentation(x,int(key))
            code=compress(x,cuts);n=len(cuts)+1
            ub=x.mean(0)+(U[:,:n-1]*d[:n-1]@V[:n-1]).reshape(x.shape)
            approx=((y-code)**2).mean()
            run[metric+'-'+key]=(code*scale).astype('f')
            rows.append(dict(metric=metric,key=key,centroids=n,marks=''.join(map(str,labels(cuts,len(x)))),
                        temporal_var=timevar,ood_var=allvar,energy=energy,identity_error=noise,ood_error=approx,
                        relative_error=np.sqrt(approx/energy),retained_time=1-((x-code)**2).mean()/timevar,
                        rank_energy=(d[:n-1]**2).sum()/(d**2).sum(),pca_error=((y-ub)**2).mean()))
        print(metric,'times',np.round(readout(train/scale,test/scale),4),
              'temporal fraction',round(1-noise/allvar,5),'rank fractions',np.round((S**2)/(S**2).sum(),4),flush=True)
    return rows,run
def audit_each(train,test):
    rows=[]
    for j in range(12):
        label=f"layer{j//6}-{'kv'[j//3%2]}-{j%3}"
        x=train[:,:,j:j+1].astype('d')
        y=test[:,:,j:j+1].astype('d')
        shots=readout(x,y);avg=x.mean(0)
        drift=((avg-avg.mean(0))**2).mean()
        for i in range(len(avg)):
            rows.append(dict(key=label,step=i+4,energy=(y[:,i]**2).mean(),drift=drift,identity=((y[:,i]-avg[i])**2).mean(),
                             own_mean=(avg[i]**2).mean(),temporal=((avg[i]-avg.mean(0))**2).mean(),decode=shots[i]))
    return rows
def write(dest,rows):
    with open(dest,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@t.inference_mode()
def main(dest='reports/native/code'):
    t.set_num_threads(1);m=Sender();dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    a,b=pool()
    states=m.send(np.r_[a,b],10)
    train=states[:len(a),3:];test=states[len(a):,3:]
    assert train.shape==(len(a),7,12,128) and test.shape==(len(b),7,12,128)
    rows,run=measure(train,test)
    write(dest/'summary.csv',rows)
    write(dest/'each.csv',audit_each(train,test))
    np.savez_compressed(dest/'profiles.npz',initial=a,heldout=b,**run)
    for r in rows:print(r['metric'],r['key'],r['marks'],round(r['relative_error'],5),round(r['retained_time'],4),flush=True)
if __name__=='__main__':main()
