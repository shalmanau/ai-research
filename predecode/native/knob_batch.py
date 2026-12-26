"""Parallel evaluation of distinct scalar edits by the exact linear identity W'x = Wx + Δ e_r x_c."""
from knob import *
from llama import Llama
import collections
def compile_edits(edits,dev):
    cells=collections.defaultdict(list)
    for i,e in enumerate(edits):cells[e.matrix].append((i,e.row,e.col,e.delta))
    compiled={}
    for key,v in cells.items():
        i,r,c,d=zip(*v)
        a,b,j=[t.as_tensor(x,device=dev,dtype=t.long) for x in (i,r,c)]
        x=t.as_tensor(d,device=dev,dtype=t.float32)
        compiled[key]=(a,b,j,x)
    return compiled
def alter(X,Y,code,key,mask=None):
    if key not in code:return Y
    ids,r,c,change=code[key]
    # [edits, arbitrary dimensions..., width]. Select one output and input coordinate for each edit.
    dest=Y.flatten(1,-2);src=X.flatten(1,-2)
    add=change[:,None]*src[ids,:,r if X.size(-1)==Y.size(-1) and int(c[0])<0 else c]
    if mask is not None:add*=mask
    dest[ids,:,r]+=add
    return Y
def normed(x,w,key,codes,mask=None):
    if key not in codes:return F.rms_norm(x,(x.shape[-1],),w[key],1.e-5)
    z=F.rms_norm(x,(x.shape[-1],),None,1.e-5)
    return alter(z,z*w[key],codes,key,mask)
def lin(x,w,key,codes,mask=None):
    return alter(x,F.linear(x,w[key]),codes,key,mask)
@t.no_grad()
def independent(m,h,edits,n=10):
    c=compile_edits(edits,h.device)
    h=h[None].expand(len(edits),*h.shape)
    states=[h];msgs=[]
    for i in range(n):
        values=[]
        for j in ('0.','1.'):
            v=lin(normed(h,m.w,j+'input_layernorm',c),m.w,j+'self_attn.v_proj',c)
            values.append(v)
            repeats=v.reshape(*v.shape[:-1],3,128).repeat_interleave(4,-2).flatten(-2)
            h=h+lin(repeats,m.w,j+'self_attn.o_proj',c)
            y=normed(h,m.w,j+'post_attention_layernorm',c)
            f=F.silu(lin(y,m.w,j+'mlp.gate_proj',c))*lin(y,m.w,j+'mlp.up_proj',c)
            h=h+lin(f,m.w,j+'mlp.down_proj',c)
        msgs.append(t.stack(values,-2))
        states.append(h)
    return t.stack(states,-2),t.stack(msgs,-3)
def bend(z,cut=3):
    return 1-F.cosine_similarity(z[...,cut:-1,:],z[...,cut+1:,:],dim=-1)
def rank_events(z,level=3):
    b=bend(z,level)
    vals=b.argmax(-1)+level+1
    return vals
def read_rank(out):
    arr=[]
    with open(Path(out)/'sensitivity.csv') as f:
        for record in csv.DictReader(f):
            for key in ('row','col'):record[key]=int(record[key])
            for key in ('before','grad','std','absolute_max','score','norm_score','loss'):record[key]=float(record[key])
            arr.append(record)
    return arr
def select(rows,nx=2):
    # Strongest absolute derivative per tensor plus largest relative derivative. Deduplicate addresses.
    seen=set()
    for matrix,a in itertools.groupby(sorted(rows,key=lambda a:a['matrix']),lambda a:a['matrix']):
        a=list(a)
        for key in ['score','norm_score']:
            for row in sorted(a,key=lambda r:-r[key])[:nx]:
                entry0=tuple(row[k] for k in ('matrix','row','col'))
                if entry0 not in seen:
                    seen.add(entry0);yield row
def candidates(rows,multipliers):
    yield Edit('0.input_layernorm',0,-1,bf(1.),bf(1.))
    for row in rows:
        std=row['std'];coef=max(std,abs(row['before']))
        for mult in multipliers:
            param=bf(row['before']-math.copysign(coef,row['grad'])*mult)
            yield Edit(row['matrix'],row['row'],row['col'],row['before'],param)

def measures(arms,state,msg,ref):
    z=state
    stamps=rank_events(z)
    clocks={}
    for k in range(7,13):
        clocks[k]=target_score(z[...,:k+1,:],msg[...,:k,:,:],ref).detach().cpu().numpy()
    z=z.cpu()
    turns=stamps.float().cpu()
    for i,op in enumerate(arms):
        vals=turns[i]
        row=op.summary()
        row.update(when=float(vals.mean()),sd=float(vals.std(unbiased=False)),
                   early=int((vals<=8).sum()),late=int((vals>=11).sum()),size=len(vals),
                   radius3=float(z[i,:,3].norm(dim=-1).mean()),radius5=float(z[i,:,5].norm(dim=-1).mean()))
        row.update({f's{k}':float(curve[i]) for k,curve in clocks.items()})
        yield row
def as_edit(d):
    return Edit(d['matrix'],int(d['row']),int(d['col']),float(d['before']),float(d['after']))
def choose(table,k=8,n=6,kind=''):
    done=set()
    for a in sorted(table,key=lambda q:float(q['s'+str(k)])):
        op=as_edit(a)
        if op.address in done or kind not in op.matrix or not op.delta:continue
        done.add(op.address)
        yield op
        if len(done)>=n:return

@t.no_grad()
def screen(base='reports/native/knob',n=4,step=96):
    t0=time.monotonic();m=First()
    root=Path(base)
    x=m.enter(source_ids(n))
    ref=targets(m,x,12)
    settings=list(select(read_rank(root),nx=2))
    options=[.5,1,2,4,8,12,16,24,32,48,64,-1,-4,-12,-32]
    choices=list(dict.fromkeys(candidates(settings,options)))
    print('addresses',len(settings),'candidates',len(choices),'ids',n,flush=True)
    table=[]
    for j in range(0,len(choices),step):
        group=choices[j:j+step]
        state,msg=independent(m,x,group,12)
        table.extend(measures(group,state,msg,ref))
        save_csv(root/'scan.csv',table)
        q=min(table,key=lambda p:p['s8'])
        print('count',len(table),round(time.monotonic()-t0,2),'best',as_edit(q),round(q['s8'],5),'event',q['when'],flush=True)
    for k in [8,12,7,9]:
        picked=list(choose(table,k,4))
        print(k,picked)
if __name__=='__main__':t.set_num_threads(1);screen()
