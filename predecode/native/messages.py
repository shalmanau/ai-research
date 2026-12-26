"""Intervene on two attention connections from the first position across recurrent steps."""
from counter import *
from codebook import pool
def templates(m):
    # Recreate from frozen 64 random IDs, with no passage or teacher output.
    ids=pool()[0]
    h=m.E[t.as_tensor(ids,device=m.dev)].float()
    signals,_=signal(m,h,10)
    arr=signals[:,6:].reshape(len(h),7,-1)
    mean=arr.double().mean(0).float()
    scale=arr.float().reshape(len(h),7,12,128).square().mean((0,1,3)).sqrt().repeat_interleave(128).clamp(min=1.e-6)
    return mean,scale
def groups(x,boundaries):
    return t.cat([a.mean(0,keepdim=True).expand_as(a) for a in t.tensor_split(x,boundaries,dim=0)])
def choose(bank,limit,end=12,style='late'):
    assert bank.shape==(7,1536)
    if style=='late':idx=t.arange(4,end+1,device=bank.device)-limit+6
    elif style=='even':idx=((t.arange(4,end+1,device=bank.device)-4)*6/(limit-4)).round().long()
    else:raise KeyError(style)
    return bank[idx.clamp(0,6)]
def rules(bank):
    cases={1:[],2:[5],3:[5,6],4:[3,5,6],5:[2,4,5,6],6:[2,3,4,5,6],7:list(range(1,7))}
    return {f'states-{n}':groups(bank,ii) for n,ii in cases.items()}
def linear(bank,scale,n):
    cen=bank.mean(0)
    y=(bank-cen)/scale
    _,_,V=t.linalg.svd(y.double(),full_matrices=False)
    P=V[:n].float()
    return cen+(y@P.T@P)*scale,P
def full_shape(x):
    return x.reshape(len(x),-1,2,384)
def recovered(exact,repl,n,transformed=False):
    """After three steps, all sender signals in repl are independent of the text."""
    if repl.ndim==2:repl=repl[None].expand(n,-1,-1)
    return t.cat([exact[:,:6],full_shape(repl)],1)
def schedules(m,x,bank,scale,targets,extended=True,end=12):
    n=len(x)
    original,_=signal(m,x,end+5)
    msg=original[:,:end*2]
    true=msg[:,6:].reshape(n,end-3,-1)
    true10=true[:,:7]
    bank1,P=linear(bank,scale,1)
    bank2,_=linear(bank,scale,2)
    patterns=rules(bank)
    programs=[]
    def add(key,name,value):
        out=recovered(msg,value,n)
        assert out.shape==msg.shape
        programs.append((key,name,out))
    add('reference','natural',true)
    add('reference','frozen',true[:,:1].expand_as(true))
    add('reference','four',bank[0].expand(end-3,-1))
    add('reference','average',bank.mean(0).expand(end-3,-1))
    foreign,_=signal(m,m.E[t.as_tensor([17],device=m.dev)],end)
    add('reference','foreign',foreign[:,6:].reshape(1,end-3,-1).expand(n,-1,-1))
    for k in targets:
        key='horizon-'+str(k)
        label=choose(bank,k,end)
        late=(t.arange(4,end+1,device=m.dev)-k+6).clamp(0,6)
        for tag,table in patterns.items():
            add(key,tag,choose(table,k,end))
        add(key,'even',choose(bank,k,end,'even'))
        add(key,'last',choose(groups(bank,[6]),k,end))
        add(key,'rank1',choose(bank1,k,end))
        add(key,'rank2',choose(bank2,k,end))
        add(key,'reverse',choose(patterns['states-3'].flip(0),k,end))
        add(key,'swap',choose(patterns['states-3'][[0,1,2,3,4,6,5]],k,end))
        add(key,'individual',true10[:,late])
        add(key,'offset',label[None]+true[:,:1]-bank[:1])
        drift=label-bank[(t.arange(4,end+1,device=m.dev)-4).clamp(0,6)]
        add(key,'add-drift',true+drift[None])
        add(key,'add-rank1',true+((drift/scale)@P.T@P*scale)[None])
        # Preserve the natural path until the last one/two/three actual steps, then replace the sender.
        for steps in (1,2,3):
            use=(t.arange(4,end+1,device=m.dev)>k-steps)[None,:,None]
            add(key,'terminal'+str(steps),t.where(use,label[None],true))
        if extended:
            q=recovered(msg,choose(patterns['states-3'],k,end),n)
            for pick in ('k','v'):
                programs.append((key,pick,blended(msg,q,pick)))
            for layer in (0,1):
                programs.append((key,f'layer{layer}',blended(msg,q,layers=(layer,))))
                for group in range(3):
                    programs.append((key,f'only{layer}{group}',blended(msg,q,layers=(layer,),heads=(group,))))
                    alt=blended(q,msg,layers=(layer,),heads=(group,))
                    programs.append((key,f'omit{layer}{group}',alt))
    assert len(set((a,b) for a,b,*_ in programs))==len(programs)
    return programs
@t.inference_mode()
def run(dest,dev='cpu',sample='validation',n=6,T=128,offset=0,light=False):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=model('llama',dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    u=ids(m,sample,n,T,offset=offset)
    z,_=m.trajectory(u,12)
    start=time.monotonic()
    bank,scale=templates(m)
    targets=[8,10] if light else [7,8,9,10,11,12]
    programs=schedules(m,z[0][:,0],bank,scale,targets,extended=(not light))
    if light:programs=[p for p in programs if p[1] in ('natural','average','states-3','individual','states-7','rank1')]
    ts=(8,10) if light else range(6,13)
    rec=Recorder(m,u,m.exit(z[10]),dest,sample,start)
    for k in ts:rec.add(z[k],'ref','native',k,-1)
    for h,group,label,k in stream(m,z[3],3,programs,ts,stepbatch=16):
        if label=='natural':
            r=error(h[:,1:],z[k][:,1:]).item()
            assert r<.003
        rec.add(h,group,label,k,3)
    rec.flush()
    np.savez_compressed(dest/'codes.npz',mean=bank.cpu().numpy(),scale=scale.cpu().numpy())
    return rec.rows
if __name__=='__main__':t.set_num_threads(1);run('reports/native/ai-small',n=1,T=24,light=True)
