"""What happens 2,000 positions from the clock? Unpadded 2048-ID sequences, 2047 input rows."""
from common_signal import controls,actual
from scheduler_controls import early
from tempo import Context,build_slots
from codebook import write
from llama import *
from timegrid import readout
from longtexts import examples,digest
import time,os
def interventions(m,noise,weights):
    D=t.as_tensor(noise['change'][:,:,1],device=m.dev)
    W=t.as_tensor(weights['weight'],device=m.dev)
    assert t.equal(t.as_tensor(weights['V'],device=m.dev),D)
    score=noise['integrated'].sum(-1)
    return [(g+'-'+key,v,w) for g,key,v,w in controls(D,W,score,True)
                   if key in ['value','early4','inverted4','noise','noise4']]
def bank(m,Q,z,cases,clock):
    k=m.L;C=3*(Q.shape[1]+1)//4
    for j in [10,9,8,7]:
        yield f'raw-{j}',z[j]
        if j in [8,7]:yield f'lead-{j}',early(m,z[0],j)
    for name,value,weights in cases:
        yield name,actual(m,z[3],8,3,value[None],None if weights is None else weights[None])[0]
    for j in [8,10]:
        ch=Context(m,len(Q),Q.shape[1],j,clock)
        yield f'virtual-{j}',ch.prefill(Q)
def suffix(m,Q,z,clock):
    C=3*(Q.shape[1]+1)//4
    kept=Q[:,:C];query=Q[:,C:]
    for p,k in [(8,10),(10,8),(6,10)]:
        for signaling in (True,False):
            ctx=Context(m,len(Q),C,p,clock if signaling else None)
            h=ctx.prefill(kept)
            if not signaling:
                err=float((h-z[p][:,:C]).norm()/z[p][:,:C].norm());assert err<.0005,err
            for rule in ['repeat','end','phase']:
                for how in (['active','old'] if signaling else ['plain']):
                    t0=ctx.fork(query.shape[1],k,rule,p if how=='old' else 'active')
                    yield f'{p}-{k}-{rule}-{how}',t0.consume(query)
def padded(v):return t.cat([v,t.zeros_like(v[:,-1:])],dim=1)
def pack(m,U,ref,iterator,skip,normalized):
    refs=padded(m.exit(ref))
    names=[];obs=[]
    for label,v in iterator:
        assert label not in names and v.shape==ref.shape
        y=v if normalized else m.exit(v)
        r=readout(m,refs,U,padded(y)[None],chunk=96,offset=skip)[0]
        assert np.isfinite(r).all()
        names.append(label);obs.append(r)
    return names,np.stack(obs)
def arrays(m,Q,clock,cases):
    R=Q[:,:-1];C=3*Q.shape[1]//4
    z,_=m.trajectory(R,10)
    keys,table=pack(m,Q,z[10],bank(m,R,z,cases,clock),4,False)
    skeys,stab=pack(m,Q[:,C:],z[10][:,C:],suffix(m,R,z,clock),0,True)
    own=np.stack([table[keys.index(k),:,C-4:] for k in ('raw-10','raw-8','virtual-8','virtual-10')])
    return keys,table,['raw-10','raw-8','virtual-8','virtual-10']+skeys,np.concatenate([own,stab])
def record(out,tag,keys,scores,starts):
    np.savez_compressed(out/(tag+'.npz'),stats=scores,keys=np.array(keys))
    rows=[]
    for k,data in zip(keys,scores):
        for low,high in starts:
            value=data[:,low-starts[0][0]:high-starts[0][0]].astype('d')
            if not value.size:continue
            a,b,c,d=value.mean((0,1))
            rows.append(dict(method=k,left=low,right=high,sequences=len(data),positions=value.shape[0]*value.shape[1],
                        agree=a*100,accuracy=b*100,nll=c,kl=d))
    write(out/(tag+'.csv'),rows)
@t.inference_mode()
def run(dest,tag,dev='cpu',light=False,known=None):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=Llama(dev)
    start=time.monotonic();out=Path(dest);out.mkdir(parents=True,exist_ok=True)
    u,meta=examples(m.tok,tag)
    print(tag,digest(u),flush=True)
    if known is not None:assert digest(u)==known
    (out/(tag+'.json')).write_text(json.dumps(meta,indent=2))
    if light:u=u[:1,:20]
    W=dict(np.load('signals/coef.npz'));D=dict(np.load('signals/switch.npz'))
    controls=interventions(m,D,W)
    clock=build_slots(m)['foreign']
    T=u.shape[1];C=3*T//4
    ranges=[4,16,32,64,127,256,512,1024,1536,2047]
    sections=list(zip(ranges,ranges[1:]))+[(4,127),(4,2047),(1024,2047)]
    if light:sections=[(4,T-1)]
    observations=[];pref=[];labels=None
    for j,row in enumerate(u):
        A,a,B,b=arrays(m,t.tensor(row[None],device=m.dev),clock,controls)
        if labels is None:labels=(A,B)
        assert labels==(A,B)
        observations.append(a);pref.append(b)
        if light or j in (0,1,3) or (j+1)%4==0:
            record(out,tag,A,np.concatenate(observations,1),sections)
            record(out,tag+'-query',B,np.concatenate(pref,1),[(C,T-1)])
            print(tag,len(A),len(B),j+1,round(time.monotonic()-start,1),flush=True)
    return len(u)
if __name__=='__main__':t.set_num_threads(1);run(Path('reports/native/longtrial'),'ru',light=True)
