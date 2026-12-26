"""Choose one scalar by the strongest radial projection in k ordinary single-token steps."""
from impulse_model import *
from impulse_pick import score
from impulse_eval import decisions,verify_choices

def rms(x,axes):return x.square().mean(axes).sqrt()
def autonomous(m,ids):
    """IDs has shape [sets, probes]. No reference continuation or edited dynamics are read."""
    n,batch=ids.shape
    h=m.enter(ids.flatten())
    seq,_,tape=m.single(h,m.k,trace=True)
    sl=slice(m.a,m.k)
    speed=rms((seq[:,m.a+1:m.k+1]-seq[:,m.a:m.k]).norm(dim=-1).unflatten(0,(n,batch)),(1,2))
    peak=[None for _ in range(n)]
    for j,w in enumerate(m.blocks):
        # Leading dimensions are [time,sets,probes].
        h,x,g,u=(tape[key][sl,j].unflatten(1,(n,batch)) for key in ('h','x','gate','up'))
        cos=F.linear(F.normalize(h,dim=-1),w['down'].T)
        radial=(g*u*cos).mean(2).abs().mean(0)
        row=radial.argmax(-1)
        for k,r in enumerate(row.tolist()):
            mag=float(radial[k,r])
            if peak[k] is not None and mag<=peak[k]['radial']:continue
            amp=g[:,k,:,r,None]*x[:,k]
            q=rms(amp.mean(1),0)
            c=int(q.argmax());drive=amp[:,:,c]
            projection=float((drive*cos[:,k,:,r]).mean())
            scale=m.r/(m.k-m.a)*float(speed[k])/max(1.e-20,float(w['down'][:,r].norm())*float(rms(drive,(0,1))))
            delta=-float(np.sign(projection))*min(256.*float(w['up'].abs().max()),scale)
            before=float(w['up'][r,c])
            e=Edit(j,r,c,before,bf(before+delta) if delta else before)
            peak[k]=dict(**asdict(e),project=projection,speed=float(speed[k]),radial=mag,scale=scale,
                         drive=float(q[c]),raw_delta=delta,delta=e.delta)
    return peak

def edit(row):return Edit(**{k:row[k] for k in ('j','row','col','before','after')})

@t.inference_mode()
def profile(tag):
    verify_choices()
    dest=OUT/tag
    m=Core(tag)
    base=np.random.default_rng(711043).choice(m.vmax,6,replace=False)
    ref=decisions(tag)[0]
    tic=time.perf_counter()
    first=autonomous(m,base[None])[0]
    print(tag,'original 6, one-shot',first,'exact match',ref==edit(first),'time',time.perf_counter()-tic,flush=True)
    ids=np.random.default_rng(711803).choice(m.vmax,32*6,replace=False).reshape(32,6)
    rows=[dict(model=tag,index=-1,**first)]
    for start in range(0,len(ids),8):
        choices=autonomous(m,ids[start:start+8])
        for i,row in enumerate(choices):
            rows.append(dict(model=tag,index=start+i,**row))
    write(rows,dest/'once.csv')
    verdict=[]
    for row in rows:
        a=edit(row)
        verdict.append((a.j,a.row,a.col))
    magnitude=np.abs(np.array([r['delta'] for r in rows[1:]]))
    info=dict(model=tag,ids=ids.tolist(),base=base.tolist(),choice=asdict(edit(first)),matches=ref==edit(first),
              alternatives=len(set(verdict[1:])),replication=verdict[1:].count(verdict[0]),
              cv=float(magnitude.std()/max(magnitude.mean(),1.e-10)),elapsed=time.perf_counter()-tic,
              pin=m.pin,sha=sha(dest/'once.csv'))
    print(tag,'addresses',info['alternatives'],'replication',info['replication'],'cv',info['cv'],flush=True)
    dump(info,dest/'once.json')

@t.inference_mode()
def verify(tag):
    m=Core(tag);dest=OUT/tag
    info=json.loads((dest/'once.json').read_text())
    assert info['sha']==sha(dest/'once.csv') and info['pin']==m.pin
    with (dest/'once.csv').open() as f:raw=list(csv.DictReader(f))
    rows=[]
    for r in raw:
        for name in ('j','row','col','index'):r[name]=int(r[name])
        for name in ('before','after','delta'):r[name]=float(r[name])
        rows.append(r)
    ids=np.random.default_rng(711804).choice(m.vmax,24,replace=False)
    h=m.enter(ids);s,v,_=m.single(h,m.L)
    ops=list(dict.fromkeys(edit(r) for r in rows))
    stats={}
    for i in range(0,len(ops),8):
        group=ops[i:i+8]
        y=m.single(h,m.k,edits=group)[1]
        a,b=score(m,y,v)
        for q,e in enumerate(group):stats[e]=(a[q]+b[q]).numpy()
    loss=np.stack([stats[edit(z)] for z in rows])
    assert np.isfinite(loss).all()
    np.savez_compressed(dest/'once-check.npz',ids=ids,loss=loss)
    print(tag,'held-out mean error',loss[0].mean(),'quantiles',np.percentile(loss[1:].mean(1),[0,25,50,75,100]),
          'wins',sum(loss[1:].mean(1)<.9),flush=True)

if __name__=='__main__':
    for tag in MODELS:profile(tag)
    for tag in MODELS:verify(tag)

