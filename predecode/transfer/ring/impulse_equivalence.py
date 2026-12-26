"""Equivalent scalar edits estimated on the reference path vs naive and permuted displacements."""
from impulse_model import *
from impulse_eval import decisions,verify_choices
EQUIV=OUT/'equiv'
CASES=('analytic','permuted','copied','clean','high')
ANCHORS=('auto','pilot')
def matrix(m,h,e=None):
    if e:m.apply(e)
    _,v,tape=m.single(h,m.k,trace=True)
    if e:m.apply(e,undo=True)
    return tape,v
def Fmat(tape,e):
    return (tape['gate'][:,e.j,:,e.row,None].double()*tape['x'][:,e.j].double()).flatten(0,1)
def ls(F,e,before):
    target=e.delta*F[:,e.col]
    scale=F.T@target/F.square().sum(0).clamp_min(1.e-30)
    aft=(scale+before).float().bfloat16().double()
    err=(F*(aft-before)-target[:,None]).square().sum(0)/target.square().sum()
    ideal=(F*scale-target[:,None]).square().sum(0)/target.square().sum()
    return aft,scale,err,ideal

def select(m,h,e,anchor,rng,baseline,dest):
    old=m.blocks[e.j]['up'];before=old[e.row].double()
    modified,_=matrix(m,h,e)
    F=Fmat(modified,e)
    clean=Fmat(baseline,e)
    aft,scale,err,ideal=ls(F,e,before)
    alt=ls(clean,e,before)[0]
    assert aft[e.col]==e.after and err[e.col]<1.e-16
    cap=256.*float(old.abs().max())
    delta=aft-before
    valid=(delta.abs()<=cap)&(delta!=0)
    valid[1240]=False;valid[762]=False
    ranked=err.argsort()
    pool=ranked[valid[ranked]].numpy()
    eligible=pool[err[pool].numpy()<=.02]
    if len(eligible)>=16:columns=rng.choice(eligible,16,replace=False)
    else:columns=rng.permutation(pool[:16])
    worst=np.array([i for i in pool[::-1] if i not in columns])[:16]
    assert len(set(columns)|set(worst))==32
    perm=rng.permutation(16)
    while np.any(perm==np.arange(16)):perm=rng.permutation(16)
    def candidate(c,z):
        assert np.isfinite(z)
        return Edit(e.j,e.row,int(c),float(before[c]),bf(float(z)))
    entries=[]
    for i,c in enumerate(columns):
        wc=worst[i]
        trial={'analytic':candidate(c,aft[c]),'permuted':candidate(c,before[c]+delta[columns[perm[i]]]),
               'copied':candidate(c,before[c]+e.delta),'clean':candidate(c,alt[c]),'high':candidate(wc,aft[wc])}
        for method,op in trial.items():
            local=((F[:,op.col]*op.delta-F[:,e.col]*e.delta).square().sum()/
                   (F[:,e.col]*e.delta).square().sum())
            entries.append(dict(anchor=anchor,index=i,method=method,**asdict(op),local=float(local)))
    rows=[]
    for c in range(len(before)):
        rows.append(dict(column=c,original=float(before[c]),predicted_delta=float(scale[c]),
                         after=float(aft[c]),ideal=float(ideal[c]),actual=float(err[c]),
                         eligible=int(bool(valid[c])),clean_after=float(alt[c])))
    write(rows,dest/'columns.csv');write(entries,dest/'trials.csv')
    s=t.linalg.svdvals(F);power=s.square()/s.square().sum()
    info=dict(anchor=anchor,op=asdict(e),cap=cap,valid=len(pool),passed=len(eligible),
              fill=max(0,16-len(eligible)),columns=columns.tolist(),permutation=perm.tolist(),
              singular=s.tolist(),leading=float(power[0]),effective=float(1./power.square().sum()),
              other_address=rows[762 if e.col==1240 else 1240],
              trials=sha(dest/'trials.csv'),columns_sha=sha(dest/'columns.csv'))
    dump(info,dest/'equivalence.json')
    print(anchor,'valid,passed',len(pool),len(eligible),'rank',float(power[0]),'other',info['other_address'],flush=True)
    return entries

def op(z):return Edit(**{k:z[k] for k in ('j','row','col','before','after')})

@t.inference_mode()
def freeze():
    verify_choices()
    m=Core('muon')
    auto=decisions('muon')[0]
    pilot=Edit(0,3051,762,float(m.blocks[0]['up'][3051,762]),-24.)
    assert auto.j==0 and auto.row==3051 and auto.col==1240
    h=m.enter(np.random.default_rng(711043).choice(m.vmax,6,replace=False))
    raw,_=matrix(m,h)
    for i,(tag,e) in enumerate(zip(ANCHORS,(auto,pilot))):
        dest=EQUIV/tag;dest.mkdir(exist_ok=True,parents=True)
        select(m,h,e,tag,np.random.default_rng(711731+i),raw,dest)
    cols=[EQUIV/tag/'equivalence.json' for tag in ANCHORS]
    (EQUIV/'choices.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in cols))

def committed(tag):
    dest=EQUIV/tag
    for line in (EQUIV/'choices.sha256').read_text().splitlines():
        value,path=line.split()
        assert sha(OUT/path)==value
    info=json.loads((dest/'equivalence.json').read_text())
    assert sha(dest/'trials.csv')==info['trials'] and sha(dest/'columns.csv')==info['columns_sha']
    with (dest/'trials.csv').open() as f:trial=list(csv.DictReader(f))
    for row in trial:
        for k in ('index','j','row','col'):row[k]=int(row[k])
        for k in ('before','after','local'):row[k]=float(row[k])
        assert row['anchor']==tag
    return Edit(**info['op']),trial

@t.inference_mode()
def verify_values():
    m=Core('muon')
    ids=np.random.default_rng(711733).choice(m.vmax,24,replace=False)
    for seed in range(711043,711046):
        assert not set(ids)&set(np.random.default_rng(seed).choice(m.vmax,6,replace=False))
    h=m.enter(ids)
    ordinary=m.single(h,m.k)[1].double()
    for tag in ANCHORS:
        tic=time.perf_counter();dest=EQUIV/tag
        e,trial=committed(tag)
        m.apply(e)
        y=m.single(h,m.k)[1].double()
        m.apply(e,undo=True)
        den=(ordinary-y).square().sum(-1)
        options=list(dict.fromkeys(op(row) for row in trial))
        stats={}
        for start in range(0,len(options),8):
            group=options[start:start+8]
            _,v,_=m.single(h,m.k,edits=group)
            for ii,z in enumerate(group):
                diff=(v[ii].double()-y).square().sum(-1)
                stats[z]=diff.numpy()
            print(tag,start,len(options),'elapsed',round(time.perf_counter()-tic),flush=True)
        num=np.stack([stats[op(row)] for row in trial])
        np.savez_compressed(dest/'value.npz',ids=ids,num=num,den=den.numpy())
        for row,d in zip(trial,num):row['D']=float(d.sum()/float(den.sum()))
        write(trial,dest/'details.csv')
        for method in CASES:
            D=[r['D'] for r in trial if r['method']==method]
            print(tag,method,np.round(np.percentile(D,[0,25,50,75,100]),5),flush=True)
if __name__=='__main__':
    if '--eval' not in sys.argv:freeze()
    if '--freeze' not in sys.argv:verify_values()

