"""Full-vocabulary check of the short sink pilot; no changes to the first four scores are counted."""
from sinkphase import *
class Head:
    tag='llama';dev='cpu'
    def __init__(self):
        self.tok=Tokenizer.from_file(str(get(self.tag,'tokenizer.json')))
        w=load_file(get(self.tag,'model.safetensors'))
        self.n=w['model.norm.weight'].float()
        self.W=w['lm_head.weight'].float()
    def read(self,x):return F.rms_norm(x,(x.shape[-1],),self.n,1.e-5)
    def score(self,h):return F.linear(h,self.W)
def measure_head(m,key,arr,truth,offset=4,base='native',chunk=192):
    u=truth[:,offset+1:].reshape(-1);out=[]
    for i in range(0,len(key),max(1,chunk//len(u))):
        sub=key[i:i+max(1,chunk//len(u))]
        x=t.cat([arr[q][:,offset:-1].flatten(0,1) for q in sub])
        p=m.score(m.read(x))
        v=p.argmax(1);w=u.repeat(len(sub))
        y=(p.logsumexp(1)-p.gather(1,w[:,None]).squeeze(1))
        rows=t.stack([v,v==w,y],1).view(len(sub),len(u),3)
        out+=list(rows.unbind(0))
    data=dict(zip(key,out));ans=data[base][:,0];acc={}
    for q,r in data.items():
        stats=t.stack([r[:,0]==ans,r[:,1],r[:,2]],1).view(len(truth),-1,3)
        acc[q]=stats.numpy()
    return acc
@t.inference_mode()
def pilot():
    p=Path('reports/native/sinkpilot')
    d=np.load(p/'states.npz')
    m=Head();x=t.tensor(d['states']);names=d['variants'];rows=[]
    truth=ids(m,'validation',1,48)
    h={f'{name}_{t+5}':xx for t,xxs in enumerate(x) if t+5 in (8,9,10,11) for name,xx in zip(names,xxs[:,None])}
    A=measure_head(m,list(h),h,truth,base='native_10')
    for key,v in A.items():
        a,b,c=v.mean((0,1));name,step=key.split('_')
        row=dict(method=name,step=step,positions=int(v.size/3),agreement=100*a,accuracy=100*b,nll=c)
        rows.append(row);print(name,step,round(a*100,2),round(b*100,2),round(c,4),flush=True)
    record(p,rows,'words')
    np.savez_compressed(p/'words.npz',**A)
if __name__=='__main__':t.set_num_threads(1);pilot()
