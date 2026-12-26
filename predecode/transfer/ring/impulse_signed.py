"""One unedited prefix of each isolated ID determines the signed-column rule."""
from impulse_model import *
from impulse_pivots import read_choice,windows
from impulse_eval import scores,Full
DEST=OUT/'signed'
PIV=OUT/'pivots'
DEPTHS={'muon':(7,8,9),'lee':(6,),'lee4':(3,)}
def classify(m,groups):
    n,batch=groups.shape
    x=m.enter(groups.flatten())
    seq,_,tape=m.single(x,max(DEPTHS[m.tag]),trace=True)
    bydepth={}
    for k in DEPTHS[m.tag]:
        speed=(seq[:,m.a+1:k+1]-seq[:,m.a:k]).square().sum(-1).unflatten(0,(n,batch)).mean((1,2)).sqrt()
        winners=[None]*n
        for layer,w in enumerate(m.blocks):
            h,a,b,X=(tape[key][m.a:k,layer].unflatten(1,(n,batch)) for key in ('h','gate','up','x'))
            cosine=F.linear(F.normalize(h,dim=-1),w['down'].T)
            proj=a*b*cosine
            radial=proj.mean(2).abs().mean(0)
            for i,r in enumerate(radial.argmax(-1).tolist()):
                strength=float(radial[i,r])
                if winners[i] is not None and winners[i]['strength']>=strength:continue
                g=a[:,i,:,r,None]*X[:,i]
                q=g.mean(1).square().mean(0).sqrt()
                z=w['up'][r]
                Q=q*z.abs()
                direction=(g*cosine[:,i,:,r,None]).mean((0,1))
                P=z*direction
                total=float(proj[:,i,:,r].mean())
                err=abs(float(P.sum())-total)/max(1.,strength)
                assert err<2.e-5
                outward=P>0
                candidate=int(Q.masked_fill(~outward,-t.inf).argmax()) if outward.any() else None
                opts={'outward':candidate,'projection':int(P.argmax()) if outward.any() else None,
                      'q_last':int(q.argmax()),'Q_last':int(Q.argmax()),'outward_fixed':candidate}
                if m.tag=='muon' and k==m.k:
                    opts.update(q_fixed=opts['q_last'],Q_fixed=opts['Q_last'])
                cases={}
                for name,c in opts.items():
                    beta=(m.L-k)/max(1,k-m.a-int(not name.endswith('_fixed')))
                    if c is None:
                        cases[name]=None
                        continue
                    d=float(w['down'][:,r].norm())
                    gain=float(g[:,:,c].square().mean().sqrt())*d
                    assert gain>0
                    s=-int(t.sign(direction[c]))
                    if name in ('outward','projection','outward_fixed'):assert s*float(z[c])<0
                    delta=s*beta*float(speed[i])/gain
                    e=Edit(layer,r,c,float(z[c]),bf(float(z[c])+delta))
                    assert math.isfinite(e.after)
                    cases[name]=dict(**asdict(e),q=float(q[c]),Q=float(Q[c]),P=float(P[c]),
                                     rank_q=int((q>q[c]).sum())+1,rank_Q=int((Q>Q[c]).sum())+1,
                                     rank_P=int((P>P[c]).sum())+1,gain=gain,beta=beta,s=s,raw_delta=delta)
                winners[i]=dict(strength=strength,cases=cases,speed=float(speed[i]),sum_p=float(P.sum()),truth=total,
                                err=err,positive=int(outward.sum()),signals=t.stack((z,q,Q,P),-1))
        bydepth[k]=winners
    return bydepth

def edited(item):
    return Edit(**{k:item[k] for k in ('j','row','col','before','after')}) if item else None

@t.inference_mode()
def freeze(tag):
    m=Core(tag);dst=DEST/tag;dst.mkdir(parents=True,exist_ok=True)
    first=np.random.default_rng(711043).choice(m.vmax,6,replace=False)
    ids=np.random.default_rng(712992).choice(m.vmax,192,replace=False).reshape(32,6)
    assert not set(first)&set(ids.flatten())
    records=[]
    def record(data,first_index):
        for k,runs in data.items():
            for i,details in enumerate(runs):
                replica=first_index+i
                cols=details.pop('signals').numpy()
                if replica==-1:
                    np.save(dst/f'columns-{k}.npy',cols)
                    print(tag,k,[(key,edited(value)) for key,value in details['cases'].items()],flush=True)
                for name,value in details['cases'].items():
                    row=dict(model=tag,k=k,group=replica,method=name,
                             **{a:v for a,v in details.items() if a!='cases'})
                    row.update(value or {})
                    records.append(row)
    primary=classify(m,first[None])
    record(primary,-1)
    for i in range(0,len(ids),8):
        record(classify(m,ids[i:i+8]),i)
    keys=sorted(set().union(*(x.keys() for x in records)))
    write([{key:r.get(key,'') for key in keys} for r in records],dst/'choices.csv')
    files=['choices.csv']+[f'columns-{k}.npy' for k in DEPTHS[tag]]
    info=dict(model=tag,pin=m.pin,L=m.L,k=m.k,a=m.a,ids=first.tolist(),replicas=ids.tolist(),
              data={str(k):runs[0] for k,runs in primary.items()},raw={name:sha(dst/name) for name in files})
    dump(info,dst/'choices.json')

def read_signed(tag):
    dst=DEST/tag
    info=json.loads((dst/'choices.json').read_text())
    assert sha(dst/'choices.json')==json.loads((DEST/'frozen.json').read_text())[tag]
    for f,value in info['raw'].items():assert sha(dst/f)==value
    return info

@t.inference_mode()
def test(tag):
    dst=DEST/tag;tic=time.perf_counter()
    signed=read_signed(tag)
    piv=read_choice(tag)
    m=Full(tag)
    assert signed['pin']==piv['pin']==m.pin
    u,meta=windows(m)
    specs={k:{s:edited(z) for s,z in signed['data'][str(k)]['cases'].items()} for k in DEPTHS[tag]}
    pivot={key:Edit(**z) for key,z in piv['edits'].items()}
    pivot['q']=Edit(**json.loads((OUT/tag/'once.json').read_text())['choice'])
    if tag=='muon':pivot['known']=Edit(0,3051,762,float(m.blocks[0]['up'][3051,762]),-24.)
    specs[m.k].update(pivot)
    source=dict(articles=meta,ids=hashlib.sha256(u.astype('<i8').tobytes()).hexdigest())
    dump(dict(**source,cases={k:asdict(v) for k,v in pivot.items()}),PIV/tag/'windows.json')
    dump(dict(**source,cases={str(k):{n:asdict(e) if e else None for n,e in row.items()} for k,row in specs.items()}),
         dst/'windows.json')
    done={k:[] for k in specs}
    for start in range(0,len(u),4):
        inp=u[start:start+4];h=m.enter(inp)
        baseline=m.roll(h,m.L)
        raw={'teacher':baseline[m.L]}
        refs={}
        for k,variants in specs.items():
            roll={None:f'ordinary{k}'}
            raw[roll[None]]=baseline[k]
            shift=h.clone()
            shift[:,0]=m.single(h[:,0],m.L-k)[0][:,-1]
            raw[f'advance{k}']=m.roll(shift,k)[-1]
            refs[k]={'teacher':'teacher','ordinary':roll[None],'advance':f'advance{k}'}
            for name,e in variants.items():
                if e not in roll:
                    roll[e]=name+str(k)
                    raw[roll[e]]=m.roll(h,k,e)[-1]
                refs[k][name]=roll[e]
        obs=scores(m,inp,raw)
        for k,ref in refs.items():
            idx=[list(raw).index(key) for key in ref.values()]
            done[k].append(obs[idx])
            matrix=np.concatenate(done[k],1)
            np.savez_compressed(dst/f'articles-{k}.npz',methods=list(ref),scores=matrix)
            if k==m.k:
                targets=['teacher','ordinary','advance']+list(pivot)
                idx=[list(ref).index(x) for x in targets]
                np.savez_compressed(PIV/tag/'text.npz',methods=targets,scores=matrix[idx])
        print(tag,start+len(inp),round(time.perf_counter()-tic),list(raw),np.round(obs.mean((1,2))[:,0],4),flush=True)

if __name__=='__main__':
    if '--text' not in sys.argv:
        for tag in MODELS:freeze(tag)
        dump({tag:sha(DEST/tag/'choices.json') for tag in MODELS},DEST/'frozen.json')
    if '--freeze' not in sys.argv:
        for tag in MODELS:test(tag)
