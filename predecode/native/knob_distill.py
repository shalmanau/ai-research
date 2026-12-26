"""Teacher-assisted comparator to the entirely autonomous selector. One string, 24 random token IDs."""
from knob_model import *
def inspect_gradient(m,x,gold,k=8):
    weights=share(m)
    for w in weights.values():
        w.requires_grad_(True);w.grad=None
    h=x
    for i in range(k):
        h=m.step(h,None,i)
    y=m.unembed(m.exit(h[:,4:-1])).float().log_softmax(-1)
    kl=(gold.exp()*(gold-y)).sum(-1).mean()
    kl.backward()
    print('klstart',float(kl.detach()),flush=True)
    table=[]
    with t.no_grad():
        for key,w in weights.items():
            w.requires_grad_(False)
            g=w.grad;w.grad=None
            std=float(w.square().mean().sqrt());mx=float(w.abs().max())
            for kind,rank in [('abs',g.abs()),('rms',g.abs()*w.abs())]:
                idx=rank.flatten().topk(4)[1].tolist()
                for ix in idx:
                    a,b=divmod(ix,w.shape[1]) if w.ndim>1 else (ix,-1)
                    d=float(entry(g,a,b));original=float(entry(w,a,b))
                    table.append(dict(matrix=key,row=a,col=b,before=original,kind=kind,grad=d,std=std,absolute_max=mx,
                                       norm_score=abs(d)*std,score=abs(d*original),loss=float(kl)))
    return sorted(table,key=lambda r:-max(r['score'],r['norm_score']))
def synth24(m):
    u=ids(m,'noise',1,24)
    assert np.array_equal(u.cpu().numpy(),np.load('reports/native/schedule/8-noise-separate-24.npz')['inputs'])
    with t.no_grad():
        z,_=m.trajectory(u,10)
        values=m.unembed(m.exit(z[-1][:,4:-1])).float().log_softmax(-1)
    return z,values
def record_gradient(dest='reports/native/knob'):
    m=Llama();z,goal=synth24(m)
    begin=time.monotonic();scores=inspect_gradient(m,z[0],goal)
    output=Path(dest)/'noise-gradient.csv'
    save_csv(output,scores)
    print('gradient through unroll',time.monotonic()-begin,flush=True)
    for row in list(select(scores,nx=1)):
        print(row['matrix'],row['row'],row['col'],row['before'],round(row['grad'],5),flush=True)

@t.no_grad()
def records(m,z,gold,ops,k=8,batch=12,read=3):
    for i in range(0,len(ops),batch):
        e=ops[i:i+batch]
        seq=next(run_arms(m,z[0],e,k))[1]
        for j in range(0,len(seq),read):
            views=seq[j:j+read]
            pred=m.unembed(m.exit(views[:,:,4:-1])).log_softmax(-1).float()
            loss=(gold.exp()*(gold-pred)).sum(-1).mean((1,2))
            agree=(pred.argmax(-1)==gold.argmax(-1)).float().mean((1,2))
            distance=1-F.cosine_similarity(views[:,:,4:-1],z[-1][:,4:-1],dim=-1).mean((1,2))
            assert t.isfinite(loss).all()
            for op,v,u,d in zip(e[j:j+read],loss,agree,distance):
                yield dict(**op.summary(),k=k,kl=float(v),agree=float(u),dist=float(d))

def distill(dest='reports/native/knob',nkey=6):
    dest=Path(dest);m=Llama()
    clock=time.monotonic()
    z,gold=synth24(m)
    a=list(csv.DictReader(open(dest/'scan.csv')))
    best=list(choose(a,n=nkey))
    print('autonomous',best,flush=True)
    # The ranking is only used to shortlist settings for actual unlabelled teacher KL.
    grads=list(csv.DictReader(open(dest/'noise-gradient.csv')))
    for row in grads:
        for name in ('col','row'):row[name]=int(row[name])
        for name in ('std','grad','before','score','norm_score'):row[name]=float(row[name])
    def offer():
        yield from best
        order=sorted(grads,key=lambda r:-max(r['score'],r['norm_score']))
        done=set()
        for row in order:
            loc=(row['matrix'],row['row'],row['col'])
            if loc in done:continue
            done.add(loc)
            sigma=max(abs(row['before']),row['std'])
            suggested=min(60.,max(.5,.8/(sigma*abs(row['grad']))))
            for scale in [.25,.5,1.,2.]:
                diff=min(60.,scale*suggested)
                yield Edit(*loc,row['before'],bf(row['before']-math.copysign(sigma*diff,row['grad'])))
            if len(done)>=12:break
        for op in best:
            for c in [.5,.75,1.25,1.5]:
                yield Edit(*op.address,op.before,bf(op.before+c*op.delta))
    table=[]
    choices=list(dict.fromkeys(offer()))
    print('alternatives',len(choices),flush=True)
    for r in records(m,z,gold,choices):
        table.append(r)
        if len(table)%12==0 or len(table)==len(choices):
            save_csv(dest/'noise-scan.csv',table)
            print('evaluated',len(table),round(time.monotonic()-clock,2),'best',min(table,key=lambda row:row['kl']),flush=True)
    top=min(table,key=lambda r:r['kl'])
    (dest/'noise-choice.json').write_text(json.dumps(top,indent=2))
if __name__=='__main__':
    t.set_num_threads(1)
    if 'gradient' in sys.argv:record_gradient()
    else:distill()
