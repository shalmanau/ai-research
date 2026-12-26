"""Interventions in a recurrent Llama; scoring omits the first four predictions.

For large runs compute full-vocabulary diagnostics on device and retain just four
statistics per method and position. Nothing from a teacher is fed to any other
position. An intervention at position 0 can read only the first input ID.
"""
from jump import *
from sinkphase import change
import time,os
def readout(m,ref,u,bank,chunk=128,offset=4,keep_logits=False):
    """bank: [methods, batch, length, channels]. Each row has an unchanged reference."""
    points=u[:,offset+1:].reshape(-1)
    f=bank[:,:,offset:-1].flatten(1,2)
    g=ref[:,offset:-1].flatten(0,1)
    N=f.shape[0]
    out=t.empty((N,len(points),4),dtype=t.float32,device=m.dev)
    for i in range(0,len(points),chunk):
        w=points[i:i+chunk,None]
        q=m.unembed(g[i:i+chunk])
        best=q.argmax(1);tgt=q.log_softmax(1);pp=tgt.exp()
        for k in range(N):
            v=m.unembed(f[k,i:i+chunk])
            u1=v.argmax(1);l=v.log_softmax(1)
            out[k,i:i+chunk]=t.stack([u1==best,u1==w[:,0],-l.gather(1,w)[:,0],(pp*(tgt-l)).sum(1)],1)
    return out.view(N,len(u),-1,4).cpu().numpy()
class Recorder:
    def __init__(self,m,u,ref,dest,test,start_time,chunk=128,block=8):
        self.m=m;self.u=u;self.ref=ref;self.dest=Path(dest);self.dest.mkdir(exist_ok=True,parents=True)
        self.test=test;self.started=start_time;self.chunk=chunk;self.block=block
        self.rows=[];self.pending=[];self.tags=[];self.count=0;self.names=set()
    def add(self,x,category,name,k,start,final=False):
        y=x if final else read(self.m,x)
        assert y.shape==self.ref.shape
        identity=(category,name,k,start)
        assert identity not in self.names
        self.names.add(identity);self.pending.append(y)
        self.tags.append(dict(model=self.m.tag,split=self.test,method=category,treatment=name,k=k,start=start))
        if len(self.tags)>=self.block:self.flush()
    def flush(self):
        if not self.pending:return
        z=t.stack(self.pending)
        stats=readout(self.m,self.ref,self.u,z,self.chunk)
        assert np.isfinite(stats).all()
        file=f'piece-{self.count:04d}.npz'
        np.savez_compressed(self.dest/file,stats=stats)
        self.count+=1
        for j,(tag,x,r) in enumerate(zip(self.tags,self.pending,stats)):
            a,b,c,d=r.astype('d').mean((0,1))
            self.rows.append(dict(**tag,piece=file,item=j,sequences=len(r),positions=r.shape[0]*r.shape[1],agree=a*100,accuracy=b*100,nll=c,kl=d,ppl=np.exp(c)))
        record(self.dest,self.rows)
        print(self.test,len(self.rows),round(time.monotonic()-self.started,2),'last',tag,round(c,4),flush=True)
        self.pending=[];self.tags=[]
def sinkplan(i,L,coarse=False):
    # First-position keep-fixed and second-position controls are defined separately.
    for scale in ([.5,1.5] if coarse else [.125,.25,.375,.5,.625,.75,.875,1.125,1.25,1.5,1.75,2.,3.]):
        yield 'scale',str(scale),i,scale,0
    for delta in ([2] if coarse else [-3,-2,-1,1,2,3,4,5]):
        j=i+delta
        if not 0<=j<=L:continue
        for op in ('state','foreign','scale-j','rotate'):
            yield op,str(delta),j,'scale' if op=='scale-j' else ('state' if op=='foreign' else op),0
    if not coarse:
        for scale in [.5,.75,1.5,2.]:
            yield 'second',str(scale),i,scale,1
        yield 'foreign',str(0),i,'state',0
def iterbank(m,z,a,foreign,schedule,ts,stop,bs=8):
    # One causal sequence of affected hidden states per candidate. K,V never propagate between candidates.
    n=len(z[0])
    for i,plan in schedule:
        block=max(bs//n,1)
        for pos in range(0,len(plan),block):
            chunk=plan[pos:pos+block]
            h0=[]
            for key,lab,j,kind,idx in chunk:
                donor=foreign[j][0,0] if key=='foreign' else z[j][:,idx]
                if key=='foreign':donor=donor.expand(n,-1)
                h0.append(change(z[i],donor,kind,idx))
            x=t.cat(h0);anchor=a.repeat(len(chunk),1,1)
            for k in range(i+1,stop+1):
                x=m.step(x,anchor,k-1)
                if k in ts:
                    for (category,lab,*_),h in zip(chunk,x.split(n)):
                        yield h,category,lab,k,i
def summary(m,u,z,a,foreign,dest,test,firsts=(3,5,7),ts=(7,8,9,10,11,12),coarse=False,save=None):
    query=Recorder(m,u,m.exit(z[m.L]),dest,test,time.monotonic())
    for k in ts:query.add(z[k],'ref','native',k,-1)
    if not coarse:
        for k in [x for x in ts if x<m.L]:
            for g in (.5,.75,1.):
                query.add(z[k]+g*(z[k]-z[1]),'h-LoopCD',str(g),k,-1)
                q,h=map(m.exit,(z[k],z[1]))
                query.add(q+g*(q-h),'z-LoopCD',str(g),k,-1,True)
            for g in (.2,.3):query.add(q-g*h,'log-prob-CD',str(g),k,-1,True)
            query.add(z[k]+(m.L-k)*(z[k]-z[k-1]),'last-update','1',k,-1)
    query.flush()
    plans=[(i,list(sinkplan(i,m.L,coarse))) for i in firsts]
    for h,key,lab,k,i in iterbank(m,z,a,foreign,plans,ts,max(ts)):query.add(h,key,lab,k,i)
    query.flush()
    return query.rows
@t.inference_mode()
def dev(dest,m=None,dev='cpu',light=False,smoke=False):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=m or model('llama',dev)
    n=1 if smoke or light else 6
    T=32 if smoke else 128
    u=ids(m,'validation',n,T)
    seq=t.as_tensor([[17]],device=m.dev)
    other,_=m.trajectory(seq,m.L)
    z,a=m.trajectory(u,12)
    return summary(m,u,z,a,other,dest,'validation',firsts=(5,) if light or smoke else (2,3,4,5,6,7),ts=(8,9,10) if light or smoke else (6,7,8,9,10,11,12),coarse=light or smoke)
if __name__=='__main__':
    t.set_num_threads(1)
    dev('reports/native/xcpu',light=True,smoke=bool(os.getenv('SMOKE')))
