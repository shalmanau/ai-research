"""Evaluate a sparse edit exactly on every use of its parameter, including every prompt position."""
from knob_batch import *
from stories import att
from timegrid import readout
from short import ids
PREFIX='model.layers.layers.'
def share(m):
    return {key[len(PREFIX):-len('.weight')]:val for key,val in m.w.items() if key.startswith(PREFIX)}
def attention(m,X,W,j,codes,mask=None):
    e,g,s,d=X.shape
    x=normed(X,W,j+'input_layernorm',codes,mask)
    a=[lin(x,W,j+'self_attn.'+q+'_proj',codes,mask).reshape(e*g,s,-1) for q in 'qkv']
    o=att(*a,m.cs,m.sn,m.d).view(e,g,s,d)
    return X+lin(o,W,j+'self_attn.o_proj',codes,mask)
def run_arms(m,X,edits,k=8,modes=None,steps=None):
    W=share(m);n=len(edits);b,T=X.shape[:2]
    packed=compile_edits(edits,X.device)
    x=X[None].expand(n,*X.shape)
    mask=None
    if modes is not None:
        assert len(modes)==n
        token=t.arange(T,device=m.dev).repeat(b)
        mask=t.stack([{'first':token==0,'other':token!=0,'both':token>=0}[k] for k in modes])
        # Each key can affect a different subset of the packed arms.
    def getmask(key):return mask[packed[key][0]] if mask is not None and key in packed else None
    masked=mask is not None
    for i in range(k):
        for j in ('0.','1.'):
            if not masked:
                x=attention(m,x,W,j,packed)
            else:
                y=normed(x,W,j+'input_layernorm',packed,getmask(j+'input_layernorm'))
                def proj(u,z):return lin(u,W,z,packed,getmask(z))
                a=[proj(y,j+'self_attn.'+a+'_proj').reshape(n*b,T,-1) for a in 'qkv']
                p=att(*a,m.cs,m.sn,m.d).reshape_as(x)
                x=x+proj(p,j+'self_attn.o_proj')
            def layer(X,z):return lin(X,W,j+'mlp.'+z+'_proj',packed,getmask(j+'mlp.'+z+'_proj'))
            y=normed(x,W,j+'post_attention_layernorm',packed,getmask(j+'post_attention_layernorm'))
            f=F.silu(layer(y,'gate'))*layer(y,'up')
            x=x+layer(f,'down')
        if steps is None and i+1==k or steps is not None and i+1 in steps:yield i+1,x
@t.no_grad()
def pilot(ops,root,split='validation',n=1,T=48,offset=2300,bs=8,k=8):
    m=Llama();u=ids(m,split,n,T,offset=offset)
    z,_=m.trajectory(u,k if k>10 else 10)
    goal=m.exit(z[10]);bank=[goal,m.exit(z[k])]
    rows=[]
    def dump():
        obs=readout(m,goal,u,t.stack(bank))
        rows.clear()
        for i,r in enumerate(obs):
            a,b,c,d=r.mean((0,1),dtype='d')
            info=Edit('full' if i==0 else 'standard',-1,-1,0.,0.) if i<2 else ops[i-2]
            rows.append(dict(**info.summary(),k=k,n=n,T=T,offset=offset,agree=100*a,accuracy=100*b,nll=c,kl=d))
        save_csv(root/f'pilot{k}.csv',rows)
        np.savez_compressed(root/f'pilot{k}.npz',stats=obs)
        print('pilot',len(bank),len(ops),'start',rows[1]['kl'],'best',min(rows[2:],key=lambda r:r['kl']),flush=True)
    for i in range(0,len(ops),bs):
        a,b=next(run_arms(m,z[0],ops[i:i+bs],k))
        bank.extend(m.exit(y) for y in b)
    dump()
if __name__=='__main__':
    t.set_num_threads(1)
    root=Path('reports/native/knob')
    table=list(csv.DictReader(open(root/'scan.csv')))
    ops=list(choose(table,n=12))
    print(ops,flush=True)
    pilot(ops,root)
