"""One fixed input/output table per method. Share hidden states when inputs coincide exactly."""
from controls import *
from dataclasses import dataclass
@dataclass(frozen=True)
class Edit:
    key:str
    kind:str
    center:str='top'
    scale:float=1.
    ablate:str='none'
def apply_edit(codes,edit):
    if edit.kind in ('recenter','freqswap','scale','zero','topresid'):
        return reset_rows(codes,edit.kind,edit.center,edit.scale)
    return weights(codes,edit.kind,edit.center,edit.scale,edit.ablate)
def tables(codes,edits):
    return {e.key:apply_edit(codes,e) for e in edits}
def unique_key(w,i):
    # Include every distinct input ID, covering all row edits, including frequency swaps.
    return hashlib.sha256(w[i].contiguous().numpy().tobytes()).digest()
@t.inference_mode()
def static_all(c,variants,d,folder,tag,alias=False,isguard=False):
    tabs=defaultdict(list)
    ti=time.monotonic()
    count=0
    for _,b in slices(tensorize(d),6 if isguard else 12):
        x=b['alias' if alias else 'x']
        label=b['alt' if alias else 'label']
        idx=t.unique(x)
        if isguard:
            y=t.cat([x[:,1:],label[:,None]],1)
            known=t.tensor(sorted(ALL))
            other=~t.isin(y,known)
        seen={}
        for name,(wi,wo) in variants.items():
            key=unique_key(wi,idx)
            if key not in seen:
                h=modified_hidden(c,wi,x)
                seen[key]=h if isguard else takeh(h,b['len']-1)
                count+=len(x)
            h=seen[key]
            lp=F.linear(h,wo).log_softmax(-1)
            if isguard:
                pred=lp.argmax(-1)
                bad=t.isin(pred,known)&other
                tab=dict(doc=b['doc'],nll=-lp.gather(2,y[:,:,None]).squeeze(2).mean(1),
                         correct=(pred==y).float().mean(1),false_n=bad.sum(1),nonname_n=other.sum(1))
            else:
                tab=target_table(lp,b,x,label)
                tab['p_answer']=takeh(lp,label).exp()
                tab['p_cands']=tab['p_answer']+takeh(lp,tab['other']).exp()
            tabs[name].append(tab)
    joined={name:join(tab) for name,tab in tabs.items()}
    describe(c,joined,folder,tag)
    print(tag,'evaluated',count,round(time.monotonic()-ti,2),'s',flush=True)
    for name,r in joined.items():
        s=summary(r)
        print(tag,name,*[round(s[k],5) for k in ('correct','nll','pair','lexical_mass','false_name') if k in s],flush=True)
    return joined

def static_books(c,variants,folder,mode='original',limit=None):
    if mode in ('original','changed'):
        records=[r for r in json.loads((CACHE/'cbt_cases.json').read_text()) if r['kind']==mode]
    else:records=json.loads((CACHE/f'cbt-{mode}.json').read_text())
    cases=sorted(records[:limit],key=lambda r:(len(r['y']),r['doc']))
    firstchar=t.tensor([not (TOK.decode([i]) or ' ')[0].isalnum() for i in range(V)])
    groups=defaultdict(list)
    tic=time.monotonic()
    observations=0
    with t.inference_mode():
        for start in range(0,len(cases),12):
            b=cases[start:start+12]
            n=len(b)
            q=t.tensor([len(r['x'])-1 for r in b])
            lengths=t.tensor([len(r['y']) for r in b])
            L=int((q+1+lengths).max());w=int(lengths.max())
            x=t.zeros((n,L),dtype=t.long)
            y=t.zeros((n,w),dtype=t.long)
            for i,r in enumerate(b):
                ids=r['x']+r['y']
                x[i,:len(ids)]=t.tensor(ids)
                y[i,:len(r['y'])]=t.tensor(r['y'])
            idx=t.minimum(q[:,None]+t.arange(w+1)[None],(q+lengths)[:,None])
            valid=t.arange(w)[None]<lengths[:,None]
            vocab=t.unique(x)
            seen={}
            for name,(wi,wo) in variants.items():
                key=unique_key(wi,vocab)
                if key not in seen:
                    seen[key]=takeh(modified_hidden(c,wi,x),idx)
                    observations+=n
                h=seen[key]
                lp=F.linear(h,wo).log_softmax(-1)
                pred=lp.argmax(-1)
                boundary=firstchar[takeh(pred,lengths)]
                exact=((pred[:,:-1]==y)|~valid).all(1)&boundary
                loss=-lp[:,:-1].gather(2,y[:,:,None]).squeeze(2)
                groups[name].append(dict(doc=t.tensor([r['doc'] for r in b]),book=t.tensor([r['book'] for r in b]),
                       location=t.tensor([r['location'] for r in b]),tokens=lengths,guess=pred[:,0],
                       recoded=t.tensor([r.get('recoded',-1) for r in b]),answer=y[:,0],first=(pred[:,0]==y[:,0]),
                       correct=exact,nll=(loss*valid).sum(1)))
            if (start+12)%600==0:print('CBT',mode,start+12,'elapsed',round(time.monotonic()-tic,2),flush=True)
    results={}
    for name,tab in groups.items():
        r=join(tab)
        r=take(r,np.argsort(r['doc']))
        np.savez_compressed(folder/f'cbt-{mode}-{name}.npz',**r)
        stats=dict(n=len(r['doc']),exact=float(r['correct'].mean()),first=float(r['first'].mean()),
                  nll=float(r['nll'].sum()/r['tokens'].sum()),
                  by_book={str(b):float(r['correct'][r['book']==b].mean()) for b in sorted(set(r['book']))})
        results[name]=stats
        print('cbt',mode,name,stats,flush=True)
    write_json(folder/f'summary-cbt-{mode}.json',results)
    print('elapsed books',mode,observations,round(time.monotonic()-tic,2),flush=True)
    return results
