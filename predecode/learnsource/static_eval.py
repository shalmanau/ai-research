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

