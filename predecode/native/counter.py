"""One-position neural circuit and its complete K,V communications with all other positions."""
from sparse import Timer,KEYS
from timegrid import *
from sinkphase import error

def gates(name):
    if name in ('eight','four','five'):
        return [list(KEYS[0]),list(KEYS[1][:dict(eight=4,four=0,five=1)[name]])]
    if name=='random':
        r=np.random.default_rng(34920)
        return [r.choice(5376,size=4,replace=False).tolist() for j in range(2)]
    if name.startswith('one.'):
        which,key=map(int,name.split('.')[1:]);a=[[],[]];a[which]=[key]
        return a
    raise KeyError(name)
def parse(mode):
    # A pulse and a lesion may be composed, e.g. 'only-eight+scale-0.7'.
    opts=dict(start=3,pulse=5,scale=1.,keep=None,remove=None,attention=True,zero=False,constant=False)
    for act in mode.split('+'):
        if act=='natural':continue
        elif act=='noatt':opts['attention']=False
        elif act=='hold':opts['zero']=True
        elif act=='avg':opts['constant']=True
        else:
            name,val=act.split('-',1)
            if name in ('start','pulse'):opts[name]=int(val)
            elif name=='scale':opts[name]=float(val)
            elif name=='only':opts['keep']=gates(val)
            elif name=='drop':opts['remove']=gates(val)
            else:raise KeyError(act)
    return opts
def regions(m,x,j):
    s=f'model.layers.layers.{j}.'
    y=m.norm(x,s+'input_layernorm')
    k,v=[m.linear(y,s+'self_attn.'+a+'_proj') for a in ('k','v')]
    return s,k,v
def condition(m,h,j,step,plan):
    s,k,v=regions(m,h,j)
    def row(name):return m.w[s+name+'.weight']
    active=step>=plan['start']
    if (not active or plan['attention']) and not (active and plan['zero']):
        p=v.view(*v.shape[:-1],-1,m.d).repeat_interleave(4,-2).flatten(-2)
        h=h+m.linear(p,s+'self_attn.o_proj').float()
    if not active or not plan['zero']:
        y=m.norm(h,s+'post_attention_layernorm')
        if active and plan['keep'] is not None:
            cols=plan['keep'][j]
            if cols:
                A,B=(row('mlp.'+op+'_proj')[cols] for op in ('gate','up'))
                u=F.silu(F.linear(y,A))*F.linear(y,B)
                h=h+F.linear(u,row('mlp.down_proj')[:,cols])
        else:
            u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
            if active and plan['remove'] is not None:u[...,plan['remove'][j]]=0.
            h=h+m.linear(u,s+'mlp.down_proj').float()
    return h,t.stack([k,v],1)
def signal(m,x,L=12,mode='natural',start=0,constant=None):
    """x has shape (batch,width). step index r=0 means first block call 1."""
    assert m.dtype==t.float32 and m.core==2 and m.D==1536
    kwargs=parse(mode);h=x
    messages=[];trace=[]
    for step in range(start,L):
        if kwargs['constant'] and step==kwargs['start']:
            if constant is None:raise ValueError('independent donor required')
            h=constant.expand_as(h)
        if step==kwargs['pulse']:h=h*kwargs['scale']
        trace.append(h)
        for j in range(2):
            h,kv=condition(m,h,j,step,kwargs)
            messages.append(kv)
    trace.append(h)
    return t.stack(messages,1),t.stack(trace,1)
def blended(original,alternative,kind='kv',layers=(0,1),heads=(0,1,2),start=0,end=None):
    """Select a message receiver by recurrent block, K/V kind, KV group and step interval."""
    assert original.shape==alternative.shape
    out=original.clone()
    assert set(kind)<=set('kv')
    if end is None:end=out.shape[1]//2
    for j in layers:
        idx=slice(2*start+j,2*end,2)
        for key in kind:
            loc='kv'.index(key)
            for head in heads:
                sl=slice(128*head,128*(head+1))
                out[:,idx,loc,sl]=alternative[:,idx,loc,sl]
    return out
def shift(message,at,delta,limit):
    idx=t.arange(2*limit,device=message.device)
    idx[2*at:]+=2*delta
    assert (idx>=0).all() and (idx<message.shape[1]).all()
    return message[:,idx]
def replay(m,h,message,start):
    """Never use internally recomputed position 0 as a source of context.
    Every block reads precomputed position-zero messages, including control cases.
    """
    assert message.shape[0]==len(h)
    for j in range(2):
        s='model.layers.layers.'+str(j)+'.'
        y=m.norm(h,s+'input_layernorm')
        q,k,v=[m.linear(y,s+'self_attn.'+a+'_proj') for a in ('q','k','v')]
        k[:,0],v[:,0]=message[:,2*start+j].unbind(1)
        h=h+m.linear(att(q,k,v,m.cs,m.sn,m.d),s+'self_attn.o_proj').float()
        y=m.norm(h,s+'post_attention_layernorm')
        u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
        h=h+m.linear(u,s+'mlp.down_proj').float()
    return h
def stream(m,x,first,programs,ts,stepbatch=16):
    assert first<min(ts)
    n=len(x);bs=max(stepbatch//n,1)
    for p in range(0,len(programs),bs):
        batch=programs[p:p+bs];msg=t.cat([v for *_,v in batch])
        h=x.repeat(len(batch),1,1)
        for step in range(first,max(ts)):
            h=replay(m,h,msg,step)
            if step+1 in ts:
                for (category,name,_),a in zip(batch,h.split(n)):yield a,category,name,step+1
def topology(m,z,start=3,end=11):
    out=[]
    x=z[0][:,0];ref,exact=signal(m,x,end+2)
    foreign,_=signal(m,m.E[t.as_tensor([17],device=m.dev)],end+2)
    base=ref[:,:2*end]
    def add(category,key,msg):out.append((category,key,msg.expand_as(base)))
    add('replay','natural',base)
    add('replay','foreign',foreign[:,:2*end].expand_as(base))
    for label in ('hold','noatt','only-eight','noatt+only-eight','only-five','noatt+only-five',
                  'only-four','only-random','drop-four','drop-eight','drop-random',
                  'scale-0.5','scale-2.0','noatt+only-eight+scale-0.5','noatt+only-eight+scale-2.0'):
        msg,path=signal(m,x,end,label)
        add('circuit',label,msg)
    for j,keys in enumerate(KEYS):
        for v in keys:
            label=f'drop-one.{j}.{v}'
            msg,_=signal(m,x,end,label)
            add('lesion',label,msg)
    for label,alt in [('plus',shift(ref,5,2,end)),('minus',shift(ref,5,-2,end)),('stop',out[2][-1])]:
        add('broadcast',label,alt)
        for kind in ['k','v']:
            add(label,kind,blended(base,alt,kind))
        for j in (0,1):
            add(label,'layer'+str(j),blended(base,alt,layers=(j,)))
            for key in ('kv','k','v'):
                for group in range(3):
                    name=f'{key}-{j}-{group}'
                    add(label,name,blended(base,alt,key,(j,),(group,)))
        for t0 in range(start,end):
            add(label,'only'+str(t0+1),blended(base,alt,start=t0,end=t0+1))
    return out
@t.inference_mode()
def dev_circuit(dest,m=None,dev='cpu',light=False):
    if 'cuda' in str(dev):t.cuda.set_device(dev)
    m=m or model('llama',dev)
    n,T=(1,24) if light else (6,128)
    u=ids(m,'validation',n,T)
    z,p=m.trajectory(u,11)
    times=(8,9,10,11)
    q=Recorder(m,u,m.exit(z[10]),dest,'validation',time.monotonic())
    for k in times:q.add(z[k],'ref','native',k,-1)
    todo=topology(m,z)
    if light:todo=[v for v in todo if v[1] in ('natural','only-eight','drop-eight','drop-random','noatt+only-eight','hold')]
    for x,group,key,k in stream(m,z[3],3,todo,times,stepbatch=12):
        if key=='natural':
            r=error(x[:,1:],z[k][:,1:]).item()
            print('replay',k,r,flush=True)
            assert r<.003
        q.add(x,group,key,k,3)
    q.flush()
    return q.rows
if __name__=='__main__':t.set_num_threads(1);dev_circuit('reports/native/zcpu',light=True)
