"""Compare absolute and relative column effects, including an exact scaling control."""
from impulse_pick import *
from impulse_eval import verify_choices
from impulse_once import edit

def propose(m,h,reference_column=None):
    state,v,tape=m.single(h,m.k,trace=True)
    top=max(addresses(m,state,tape),key=lambda q:q['radial'])
    j,r=top['j'],top['row'];b=m.blocks[j]
    h,x,g=(tape[key][m.a:m.k,j] for key in ('h','x','gate'))
    d=b['down'][:,r]
    signal=g[:,:,r,None]*x
    q=rms(signal.mean(1),0)
    w=b['up'][r]
    Q=q*w.abs()
    align=F.linear(F.normalize(h,dim=-1),d[None]).squeeze(-1)
    def rule(c,cap=False):
        before=float(w[c]);drive=signal[:,:,c]
        projection=float((drive*align).mean())
        gain=float(rms(drive))*float(d.norm())
        scale=m.r/(m.k-m.a)*top['speed']/gain if gain else 0.
        raw_delta=-float(np.sign(projection))*(min(top['cap'],scale) if cap else scale)
        after=bf(before+raw_delta)
        if not math.isfinite(after):raise ArithmeticError('BF16 overflow')
        return dict(j=j,row=r,col=c,before=before,after=after,raw_delta=raw_delta,gain=gain,
                    q=float(q[c]),Q=float(Q[c]),q_rank=int((q>q[c]).sum())+1,Q_rank=int((Q>Q[c]).sum())+1)
    raw=rule(int(q.argmax()),True);weighted=rule(int(Q.argmax()))
    rows=[dict(col=c,current=float(w[c]),q=float(q[c]),Q=float(Q[c])) for c in range(len(q))]
    return dict(raw=raw,weighted=weighted,reference=rule(reference_column) if reference_column is not None else None),state,rows

def path(m,h,e=None):
    if e:m.apply(e)
    z,v,_=m.single(h,m.k)
    if e:m.apply(e,undo=True)
    return z,v

@t.inference_mode()
def run(tag):
    m=Core(tag);rng=np.random.default_rng(711043)
    ids=rng.choice(m.vmax,6,replace=False);h=m.enter(ids);dest=OUT/tag
    info,z,rows=propose(m,h,762 if tag=='muon' else None)
    print(tag,'choices',info,flush=True)
    write(rows,dest/'weighted-rank.csv')
    rec=dict(tag=tag,ids=ids.tolist(),proposal=info,pin=m.pin)
    dump(rec,dest/'weighted-choice.json')
    held=np.random.default_rng(711804).choice(m.vmax,24,replace=False)
    test=m.enter(held);s,v,_=m.single(test,m.L)
    val={}
    for key in ('raw','weighted'):
        e=edit(info[key])
        _,live=path(m,test,e)
        d,p=score(m,live[None],v)
        val[key]=(d+p).flatten().tolist()
    rec['held']=val
    print(tag,'v errors',np.mean(val['raw']),np.mean(val['weighted']),flush=True)
    if tag=='muon':
        baseline={key:path(m,test,edit(info[key]))[0] for key in ('raw','weighted')}
        random=np.random.default_rng(711865);scale=[]
        for layer in m.blocks:
            sign=random.choice([-1.,1.],size=m.D)
            val=t.as_tensor(sign*2.**random.integers(-3,4,size=m.D),dtype=t.float32)
            scale.append(val)
            layer['post'].mul_(val)
            for key in ('gate','up'):layer[key].div_(val)
            assert all(t.equal(layer[key],layer[key].bfloat16().float()) for key in ('post','gate','up'))
        alt,z2,rows2=propose(m,h)
        discrepancy=float((z2-z).abs().max())
        assert discrepancy<1.e-6
        before=edit(info['weighted']);after=edit(alt['weighted'])
        assert (after.j,after.row,after.col)==(before.j,before.row,before.col)
        factor=float(scale[before.j][before.col])
        assert before.before==factor*after.before and before.after==factor*after.after
        max_q=max(abs(a['Q']-b['Q']) for a,b in zip(rows,rows2))
        shift={}
        for key in ('raw','weighted'):
            new=path(m,test,edit(alt[key]))[0];old=baseline[key]
            shift[key]=dict(maximum=float((new-old).abs().max()),
                            relative=float(((new-old).norm(dim=-1)/old.norm(dim=-1).clamp_min(1.e-10)).max()))
        assert shift['weighted']['relative']<1.e-6
        rec['transformed']=dict(proposal=alt,original_diff=discrepancy,factor=factor,quality_diff=max_q,states=shift)
        print(tag,'transformed',rec['transformed'],flush=True)
    dump(rec,dest/'weighted.json')

if __name__=='__main__':
    verify_choices()
    for tag in (sys.argv[1:] or MODELS):run(tag)

