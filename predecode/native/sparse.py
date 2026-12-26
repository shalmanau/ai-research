"""Extraction without gradients, recalibration, corpus sampling or prediction labels.

The restricted subsystem is exact for its own dynamics. The network with branches
removed is a hypothesis, *not* an exact identity with the original first token.
"""
from single import *
KEYS=[(3051,1283,1436,3377),(4459,3523,497,4660)]
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-20)
class Timer:
    """h is represented in the span of h_start and the selected down-projection columns."""
    def __init__(self,m,start,keys=KEYS):
        x=np.asarray(start,dtype=np.float64).reshape(-1)
        self.splits=[len(key) for key in keys];self.S=len(x)
        self.k=sum(self.splits)+1
        self.eps=1.e-5
        self.B=np.zeros((len(x),self.k));self.B[:,0]=x
        G=[];U=[]
        q=1
        for j,key in enumerate(keys):
            row=lambda n:m.w[str(j)+'.'+n].cpu().numpy().astype(np.float64,copy=False)
            gamma=row('post_attention_layernorm')
            down=m.w[str(j)+'.mlp.down_proj'][:,list(key)].cpu().numpy()
            self.B[:,q:q+len(key)]=down
            q+=len(key)
            for vec,name in [(U,'up_proj'),(G,'gate_proj')]:
                vec.append(m.w[str(j)+'.mlp.'+name][list(key)].cpu().numpy()*gamma[None])
        self.G=np.concatenate(G)@self.B
        self.U=np.concatenate(U)@self.B
        self.R=self.B.T@self.B
    def export(self):
        return dict(D=self.S,width=self.splits,epsilon=self.eps,gram=self.R.tolist(),
                  gate=self.G.tolist(),up=self.U.tolist())
    def replay(self,n=12,amp=1.,pulse=2,keep=None,mul=None,save=False):
        a=np.zeros(self.k);a[0]=1.
        if keep is None:keep=np.ones(self.k-1)
        path=[];data=[];down=[]
        for i in range(n+1):
            if i==pulse:a*=amp
            path.append(a.copy())
            if i==n:break
            q=0
            for z,c in enumerate(self.splits):
                r=np.sqrt(a@self.R@a/self.S+self.eps)
                g=(self.G[q:q+c]@a)/r
                u=(self.U[q:q+c]@a)/r
                f=g*u/(1.+np.exp(-np.clip(g,-700,700)))
                b=keep[q:q+c]*f
                if mul is not None:b=mul(i,z,b)
                a[q+1:q+c+1]+=b
                data.append(a.copy())
                down.append(f.copy());q+=c
        return np.stack(path)@self.B.T if not save else (np.stack(path),np.stack(data),down)
def select(keys,n):
    return [k[:j] for k,j in zip(keys,n)]
def compare(path,gold):
    bend=(unit(path[1:])*unit(path[:-1])).sum(-1)
    c=(unit(path)*unit(gold)).sum(-1)
    relative=np.linalg.norm(path-gold,axis=-1)/np.linalg.norm(gold,axis=-1)
    return dict(angle=np.argmin(bend)+1,minimum=np.argmin(np.linalg.norm(path,axis=-1)),**{'rel'+str(j):v for j,v in enumerate(relative)},
            **{'cs'+str(j):v for j,v in enumerate(c)},**{'norm'+str(j):v for j,v in enumerate(np.linalg.norm(path,axis=-1))})
@t.inference_mode()
def pilot(dest='reports/native/reduced',dev='cpu'):
    import json
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    m=First(dev)
    mean=np.load('reports/native/wiring/decomp.npz')['mean'].astype('d')
    rows=[]
    for start in [3,4,5]:
        for spec in [(1,0),(2,0),(4,0),(4,1),(4,2),(4,3),(4,4)]:
            keys=select(KEYS,spec)
            eq=Timer(m,mean[start],keys)
            if start==3 and spec==(4,4):
                (dest/'timer.json').write_text(json.dumps(eq.export(),separators=(',',':')))
            for f in scale_values():
                h=eq.replay(len(mean)-start-1,f,pulse=5-start)
                scores=compare(h,mean[start:])
                r=dict(start=start,count='-'.join(map(str,spec)),amp=f,**scores)
                rows.append(r);record(dest,rows)
                if f in ([1.,2.,.7,.5] if spec==(4,4) else [1.]):
                    print(start,spec,f,scores['angle']+start,scores['minimum']+start,
                          *(round(scores['cs'+str(t-start)],4) for t in (7,8,9,10)),
                          np.round(np.linalg.norm(h,axis=-1)[5-start:11-start]).astype(int),flush=True)
if __name__=='__main__':t.set_num_threads(1);pilot()
