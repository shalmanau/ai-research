"""BM paired IOI and role-order experiments on every token of the complete vocabulary."""
from choicefactor import unit,measure,decode
from choicedata import ioi,profile
from binding import inputs,early,dial,set_value,t,np,Llama,Path,time,json,sys
from knob_model import run_arms
import hashlib,factor_extra
def grouping(tok,source,quick=False):
    data=[];seeds=[];template=[]
    if source=='ioi':
        ex=ioi(tok,'dev' if quick else 'test',count=2 if quick else None)
        if not quick:assert profile(ex)['digest']=='f786c12475c5b829efaa0ffa66203bae4dd54dbac852262a1be7efaa8890be8c'
        for i in range(len(ex)//4):
            q=[ex[i*4+j] for j in (0,2,3,1)]
            for r in q:assert r.idx==i and r.freq[r.answer]==1 and r.freq[1-r.answer]==2 and min(r.length)==max(r.length)==1
            targets=[e.targets[e.answer][0] for e in q]
            assert targets[0]==targets[3] and targets[1]==targets[2] and targets[0]!=targets[1]
            data.append([e.inputs for e in q])
            seeds.append(targets[:2]);template.append(q[0].group)
        bank=sorted({n for pair in seeds for n in pair})
    elif source=='be':
        rows,names=inputs(tok)
        us={(r['frame'],r['role'],r['name'],r['query']):r for r in rows if r['kind']=='dual'}
        for f in range(4):
            for r in range(12):
                for i in range(14):
                    q=[us[f,r,k,v] for k in (i,i+14) for v in (0,1)]
                    data.append([e['ids'] for e in q])
                    seeds.append([q[0]['goal'],q[1]['goal']]);template.append(f)
        bank=names[1]
    else:raise ValueError(source)
    if quick:
        data=data[:2];seeds=seeds[:2];template=template[:2]
    # Reverse the orientation in alternate groups. The unconditioned decoder is not told which.
    for i in range(1,len(data),2):
        data[i]=[data[i][1],data[i][0],data[i][3],data[i][2]]
        seeds[i].reverse()
    return data,np.asarray(seeds),np.asarray(template),np.asarray(bank)
def reps(m,x,length,protocol):
    batch=t.arange(len(x),device=m.dev)
    def take(z):return z[batch,length-1]
    full=protocol=='ioi'
    z=m.enter(x)[0]
    h=z
    path={0:z};s={}
    for k in range(1,13):
        h=m.step(h,None,k-1)
        if k<=2:path[k]=h
        s[k]=take(h)
        if k>=3:yield f'raw@{k}',s[k]
    yield 'extrap@9',2*s[9]-s[8]
    yield 'extrap@8',2*s[8]-s[7]
    h=t.cat([path[2][:,:1],z[:,1:]],1)
    for k in range(8):h=m.step(h,None,k)
    yield 'lead@8',take(h)
    for name,value,steps in [('az',-24.,(6,7,8,9,10)),('feedback',-19.375,(8,9)),('delay',12.,(8,10,12)),('noise',-36.,(8,)),('larger',-64.,(7,))]:
        if not full and name not in ('az','feedback'):continue
        op=dial(value);h=z;set_value(m,op)
        try:
            for k in range(1,max(steps)+1):
                h=m.step(h,None,k-1)
                if k in steps:yield name+'@'+str(k),take(h)
        finally:set_value(m,op,True)
    if full:
        v=dial(-24.)
        for _,xs in run_arms(m,z,[v,v],k=8,modes=['first','other']):
            yield 'first@8',take(xs[0]);yield 'rest@8',take(xs[1])
def read_model(m,questions,source):
    lens=t.tensor([len(q) for q in questions],device=m.dev)
    inputs=t.zeros((len(lens),int(lens.max())),device=m.dev,dtype=t.long)
    for i,v in enumerate(questions):inputs[i,:len(v)]=t.as_tensor(v,device=m.dev)
    for name,h in reps(m,inputs,lens,source):
        y=m.unembed(m.exit(h)).view(len(lens)//4,4,-1)
        assert y.shape[-1]==128256 and t.isfinite(y).all()
        yield name,y
def assess(z,tokens,bank):
    # No readout in the first two calls receives the right answer or the pair.
    labels,pred=decode(z,True)
    labels_f,small=decode(z.index_select(2,bank),False)
    reduced=t.where(small>=0,bank[small.clamp_min(0)],-1)
    observed=measure(z,tokens)
    return labels,labels_f,pred,reduced,observed
@t.inference_mode()
def run(dest,dev,source,quick=False):
    m=Llama(dev)
    rows,answers,frames,bank=grouping(m.tok,source,quick)
    indices=sorted(range(len(rows)),key=lambda i:(max(map(len,rows[i])),i))
    plan=hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    print('inputs',source,plan,len(rows),len(bank),flush=True)
    tape=[];side=[];rng=np.random.default_rng(535005)
    tic=time.monotonic();n=6 if dev=='cpu' else 16
    for start in range(0,len(indices),n):
        ix=indices[start:start+n]
        queries=[q for i in ix for q in rows[i]]
        methods=[];arr=[];extra=[]
        tokens=t.as_tensor(answers[ix],device=dev)
        band=t.as_tensor(bank,device=dev)
        for k,z in read_model(m,queries,source):
            labels,conditional,y,w,stats=assess(z,tokens,band)
            side_names,*packed=factor_extra.evaluate(z,band,rng)
            if not (side or extra):fixed=side_names
            assert fixed==side_names
            extra.append(packed)
            if not (tape or arr):codes=labels;other=conditional
            assert labels==codes and other==conditional
            arr.append((y.int().cpu().numpy(),w.int().cpu().numpy(),stats.float().cpu().numpy()))
            methods.append(k)
        if not tape:keys=methods
        assert methods==keys
        tape.append([np.stack(field,0) for field in zip(*arr)])
        side.append([np.stack(field,0) for field in zip(*extra)])
        if start%(10*n)==0 or start+n>=len(rows):print(source,start+len(ix),len(rows),round(time.monotonic()-tic,2),flush=True)
    inv=np.argsort(indices)
    pred,small,stats=[np.concatenate(v,1)[:,inv] for v in zip(*tape)]
    assert np.isfinite(stats).all() and (stats[:,:,:,1:3]>=1).all()
    np.savez_compressed(Path(dest)/(source+'.npz'),methods=keys,labels=codes,conditional=other,answers=answers,frames=frames,
        predictions=pred,restricted=small,metrics=stats,bank=bank,digest=plan)
    factor_extra.save_extra(Path(dest),source,keys,inv,fixed,side)
    print(source,stats.shape,pred.shape,flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    dest=Path('cache/bm-smoke');dest.mkdir(parents=True,exist_ok=True)
    run(dest,'cpu',sys.argv[1] if len(sys.argv)>1 else 'ioi',True)
