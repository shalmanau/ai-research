"""Score proposed word branches, plus independent reference data for scoring only."""
from phrase_data import *
from event import *
from trie_store import option_list,branches_on_path
import gzip

DELTA=(.003,.005,.010)
ADDRESSES=('short-direct','direct','largeDirect')
MODES=('recent','mode','first','cache')+tuple(a+'-'+s for a in ADDRESSES for s in ('start','mean'))
SUPPLEMENT=('suffix','suffix-count')
LEDGERS=('wait','half','temper','uniform','event','other','placebo')

def propose(prefix,visible_q,sims):
    """No answer or right-hand text is admitted to this function."""
    pieces=spans(prefix)
    if not pieces:return [],{k:-1 for k in MODES+SUPPLEMENT}
    words=list(dict.fromkeys(w for i,j,w in pieces))
    nums=[words.index(w) for i,j,w in pieces]
    last=np.array([max(i for i,v in enumerate(nums) if v==k) for k in range(len(words))])
    def pick(values):
        cum=np.bincount(nums,weights=np.asarray(values,dtype=float),minlength=len(words))
        return int(max(range(len(words)),key=lambda i:(cum[i],last[i])))
    out=dict(recent=nums[-1],first=nums[0],mode=pick(np.ones(len(nums))))
    # Historical text frequently has an identical multiword title or collocation.
    overlap=[]
    for i,j,w in pieces:
        width=0
        while width<min(16,i) and prefix[i-1-width]==prefix[-1-width]:width+=1
        overlap.append(width)
    out['suffix']=nums[max(range(len(nums)),key=lambda j:(overlap[j],j))]
    out['suffix-count']=pick([2.**k for k in overlap])
    # Missing predecessor at position zero gets the uninformative cosine zero.
    out['cache']=pick([np.exp(20.*(sims[i-1] if i>0 else 0.)) for i,j,w in pieces])
    for key in ADDRESSES:
        masses=visible_q[key]
        out[key+'-start']=pick([masses[i] for i,j,w in pieces])
        out[key+'-mean']=pick([np.mean(masses[i:j]) for i,j,w in pieces])
    assert set(out)==set(MODES+SUPPLEMENT)
    chosen=sorted(set(out.values()))
    return [words[i] for i in chosen],{k:chosen.index(v) for k,v in out.items()}

def evidence(groups,d,raw,next_token,valid):
    """Observe raw text only up to the query. No suggestion or target in these accounts."""
    py=raw.gather(2,next_token[:,:,None]).squeeze(2)
    mass=raw[:,:,d].sum(2).numpy()
    z=(py.clamp_min(1.e-40).log()*valid).sum(1).numpy()
    values=dict(half=(py.rsqrt()/raw.sqrt().sum(2)).numpy(),temper=(py**(-.25)/raw.pow(.75).sum(2)).numpy(),
                uniform=(1./(V*py)).numpy())
    classes={}
    for label,key in [('event','unread'),('other','other'),('placebo','placebounread')]:
        ids=groups[key]
        mask=t.zeros(V,dtype=t.bool);mask[ids]=True
        total=raw[:,:,ids].sum(2)
        classes[label]=total.numpy()
        values[label]=(mask[next_token]/total).numpy()
    n,w=py.shape
    valid=valid.numpy()
    # Vectorized ledgers for the same prefix; the model and all features are causal.
    numer=np.stack([np.ones((n,w))]+[values[k] for k in LEDGERS[1:]],1)
    e=np.stack([classes[k] for k in LEDGERS[-3:]],1)
    out={}
    for delta in DELTA:
        S=np.zeros((n,len(LEDGERS)))
        peak=np.zeros_like(S)
        for i in range(w):
            A=S+delta
            amount=(-np.expm1(-A)).clip(0,1.-1.e-13)
            amount[:,0]=0.
            need=event_cost(A[:,-3:],e[:,:,i],math.log(2.))
            amount[:,-3:]=np.where(mass[:,i,None]>=.01,np.minimum(amount[:,-3:],need),0.)
            # Only now incorporate the observed token's likelihood ratio.
            gain=np.log1p(amount*(numer[:,:,i]-1.))
            S=np.where(valid[:,i,None],A+gain,S)
            peak=np.maximum(peak,np.where(valid[:,i,None],delta-S/(i+1),0.))
        assert np.min(S)>-1.e-9 and peak.max()<=delta+1.e-9
        out[str(delta)]=(S,peak)
    return z,out

def path_row(p,seq,lex=None):
    """Treat the best boundary token as the last member of the requested continuation."""
    n=len(seq)
    assert p.shape[0]>=n+1
    frame=p[:n+1]
    boundary=int(frame[-1].masked_fill(~t.from_numpy(BOUND),-1.).argmax())
    tokens=list(seq)+[boundary]
    top=frame.topk(2,-1)
    chosen=frame[t.arange(n+1),t.tensor(tokens)]
    exact=(top.indices[:,0]==t.tensor(tokens))&(top.values[:,0]>top.values[:,1])
    path=list(zip(chosen.tolist(),top.values[:,0].tolist(),exact.tolist()))
    forecast=frame.argmax(-1).tolist()
    stats=dict(path=path,boundary=boundary,origin=forecast)
    if lex is not None:stats.update(branches_on_path(frame,seq,lex))
    return stats

@t.inference_mode()
def prompts(net,records,flip=False):
    c,pp,d=net
    n=len(records)
    L=max(len(r['x'])+len(r['y']) for r in records)
    values=t.zeros((n,L),dtype=t.long)
    q=t.tensor([len(r['x'])-1 for r in records])
    for i,r in enumerate(records):
        chain=r['x']+r['y']
        values[i,:len(chain)]=t.tensor(chain)
        if flip:values[i,q[i]+1:]=t.arange(L-int(q[i])-1)+1
    idx=t.arange(L)[None].expand_as(values)
    keys,post,z,p=frozen(c,values,idx,precise=True)
    visible=t.arange(L-1)[None,:]<q[:,None]
    base,accounts=evidence(c.groups,d,p[:,:-1],values[:,1:],visible)
    final=post[t.arange(n),q]
    sims=t.nn.functional.cosine_similarity(final[:,None,:],post,dim=-1).numpy()
    weights={}
    for a in ADDRESSES:
        mass=pp[a](keys,final[:,None,:],z[t.arange(n),q][:,None],q[:,None])[0][:,0,:-1]
        assert not (mass[t.arange(L)[None,:]>q[:,None]]>0.).any()
        weights[a]=mass.numpy()
    result=[]
    for i,r in enumerate(records):
        variants,rules=propose(r['x'],{a:v[i,:len(r['x'])] for a,v in weights.items()},sims[i,:len(r['x'])])
        balance={k:[a[i].tolist(),b[i].tolist()] for k,(a,b) in accounts.items()}
        lex=option_list(r['x'],sims[i,:len(r['x'])],p[i,q[i]].numpy())
        reference=path_row(p[i,q[i]:],r['y'],lex) if not flip else None
        result.append(dict(doc=r['doc'],group=r['book'],length=len(r['x']),gold=r['y'],
              logp=float(base[i]),ledger=balance,proposals=variants,rules=rules,reference=reference,lex=lex))
    return result

@t.inference_mode()
def branches(c,items):
    """Each candidate is run separately along its own path, with no reference text appended."""
    n=len(items)
    L=max(len(x)+len(a) for x,a,_ in items)
    count=max(len(a)+1 for x,a,_ in items)
    X=t.zeros((n,L),dtype=t.long)
    idx=t.zeros((n,count),dtype=t.long)
    for i,(x,a,_) in enumerate(items):
        joint=x+list(a)
        X[i,:len(joint)]=t.tensor(joint)
        idx[i]=t.arange(len(x)-1,len(x)-1+count).clamp_max(len(joint)-1)
    p=frozen(c,X,idx,precise=True)[3]
    return [path_row(p[i],a,lex) for i,(x,a,lex) in enumerate(items)]

def file_at(part,seed):
    return PHRASE/f'{part}-{seed}.json.gz'

def material(net,part):
    seed=net[0].seed
    records=load_phrases(part)
    t0=time.monotonic()
    out=[]
    for start in range(0,len(records),6):
        group=records[start:start+6]
        batch=prompts(net,group)
        if start==0:
            alt=prompts(net,group,True)
            for x,y in zip(batch,alt):
                assert x['rules']==y['rules'] and x['proposals']==y['proposals']
                assert x['lex']['words']==y['lex']['words']
                np.testing.assert_allclose(x['lex']['stats'],y['lex']['stats'],rtol=0.,atol=1.e-8)
                for k,v in x['ledger'].items():np.testing.assert_allclose(v,y['ledger'][k],rtol=0.,atol=1.e-8)
            print('causality check passed',seed,part,flush=True)
        out.extend(batch)
        if (start+6)%600==0:print('prefix',seed,part,start+6,round(time.monotonic()-t0,2),flush=True)
    pending=[]
    for i,row in enumerate(out):
        row['paths']=[None]*len(row['proposals'])
        for j,candidate in enumerate(row['proposals']):
            # Evaluate *all* candidate branches independently, including a branch matching gold.
            pending.append((i,j,records[i]['x'],candidate))
    pending.sort(key=lambda t:len(t[2])+len(t[3]))
    max_error=0.
    for start in range(0,len(pending),12):
        batch=pending[start:start+12]
        paths=branches(net[0],[(x,w,out[i]['lex'] if j==out[i]['rules']['cache'] else None)
                               for i,j,x,w in batch])
        for (i,j,x,word),u in zip(batch,paths):
            row=out[i]
            row['paths'][j]=u
            if list(word)==row['gold']:
                err=float(np.max(np.abs(np.array(u['path'])-np.array(row['reference']['path']))))
                max_error=max(max_error,err)
                assert err<1.e-4
        if (start+12)%1200==0:print('branch',seed,part,start+12,len(pending),round(time.monotonic()-t0,2),flush=True)
    if part=='develop':
        # The original pilot predated the added lexical-competition audit.
        for row in out:
            row.pop('lex')
            for path in [row['reference'],*row['paths']]:
                for key in ('boundary_path','boundary_mass','strongest_other','competitors'):
                    path.pop(key,None)
    file=file_at(part,seed)
    data=json.dumps(out,separators=(',',':')).encode()
    file.write_bytes(gzip.compress(data,compresslevel=5,mtime=0))
    stats=dict(seed=seed,part=part,rows=len(out),branches=len(pending),
               max_branch_error=max_error,seconds=time.monotonic()-t0,sha=sha(file),
               mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    write_json(PHRASE/f'{part}-{seed}.json',stats)
    print('done',stats,flush=True)

def collected(part,seed):
    p=file_at(part,seed)
    assert sha(p)==json.loads((PHRASE/f'{part}-{seed}.json').read_text())['sha']
    return json.loads(gzip.decompress(p.read_bytes()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,nargs='+',default=list(SEEDS))
    parser.add_argument('--part',nargs='+',default=['develop'])
    args=parser.parse_args()
    for seed in args.seed:
        net=restored(seed,ADDRESSES)
        for part in args.part:
            if file_at(part,seed).exists():
                collected(part,seed)
                continue
            material(net,part)
