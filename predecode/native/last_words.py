"""BJ. Did a strong extrapolation baseline just improve contextual copying? Descriptive decomposition."""
from items import *
from scipy.stats import binomtest
from collections import Counter
import unicodedata as ud
def tokclean(s):
    return ''.join(ch.casefold() for ch in ud.normalize('NFKC',s) if ch.isalnum())
def occurrence(xs,segment):
    return [i for i in range(len(xs)-len(segment)+1) if xs[i:i+len(segment)]==segment]
def features(text,ids,P):
    early=ids[:P];tail=ids[P:];prefix,word=text.rsplit(' ',1)
    words=prefix.split()
    z=tokclean(word)
    norm=[tokclean(v) for v in words]
    occurs=occurrence(early,tail)
    nocase=bool(z and z in norm)
    distance=P-occurs[-1] if occurs else -1
    return dict(seen=int(bool(occurs)),prior_count=len(occurs),seen_nocase=int(nocase),
            seen_case=int(word in words),first_seen=int(tail[0] in early),single=int(len(tail)==1),
            capital=int(bool(word) and word[0].isupper()),length=len(tail),context=P,distance=distance,
            within32=int(0<distance<=32),over32=int(distance>32),first_letter=int(bool(word) and word[0].isalpha()))
def breakdown(flags):
    out={'all':np.ones(len(flags),bool)}
    for key in ['seen','seen_nocase','seen_case','first_seen','single','capital']:
        p=np.array([r[key] for r in flags],bool)
        out[key]=p;out['not_'+key]=~p
    for first in ['seen','seen_nocase']:
        for second in ['capital','single']:
            for a in [first,'not_'+first]:
                for b in [second,'not_'+second]:
                    out[a+'_'+b]=out[a]&out[b]
    for key in ('within32','over32'):out[key]=np.array([r[key] for r in flags],bool)
    return out
def dump(file,table):
    with open(file,'w') as f:w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
def calculate(flag,z,methods,segments,where):
    results=[]
    for group,mask in segments.items():
        n=int(mask.sum())
        if not n:continue
        L=np.array([a['length'] for a in flag])[mask]
        toks=int(L.sum())
        a=z[mask,0];ref=a[:,4].astype(bool)
        for k,name in enumerate(methods):
            w=z[mask,k]
            hit=w[:,4].astype(bool)
            gain=int((hit&~ref).sum());lost=int((~hit&ref).sum())
            p=binomtest(gain,gain+lost).pvalue if gain+lost else 1.
            results.append(dict(group=group,method=name,n=n,n_tok=toks,hits=int(hit.sum()),rate=hit.mean()*100,
                       delta_vs_full=(gain-lost)/n*100,wins=gain,losses=lost,discordant_p_exploratory=p,
                       nll_token=w[:,0].sum()/toks,nll_diff_vs_full=(w[:,0]-a[:,0]).sum()/toks,
                       nll_word=w[:,0].mean(),nll_delta_word=(w[:,0]-a[:,0]).mean()))
    dump(where,results)
    return results
def source_audit():
    root=Path('data/nforge/testwords')
    with np.load(root/'lambada-0.npz') as data:
        methods=list(map(str,data['methods']))
        order=np.argsort(data['index'])
        assert len(order)==5153 and np.array_equal(data['index'][order],np.arange(len(order)))
        z=data['metrics'][order].astype(float)
        assert np.all(data['choice']==0) and np.all(data['target']==0) and not data['cut'].any()
        n0=data['prefix'][order];n1=data['length'][order]
    tokenizer=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    examples0=list(rows('lambada'))
    assert len(examples0)==len(order)
    flags=[];dig=hashlib.sha256()
    for i,r in enumerate(examples0):
        s=r['text'];prefix,word=s.rsplit(' ',1)
        p=tokenizer.encode(prefix,add_special_tokens=False).ids
        y=tokenizer.encode(' '+word,add_special_tokens=False).ids
        ids=tokenizer.encode(s,add_special_tokens=False).ids
        assert p+y==ids and len(p)==n0[i] and len(y)==n1[i]
        dig.update(np.asarray([i,0,0,len(p),len(y)]+ids,'<i4').tobytes())
        flags.append(dict(id=i,**features(s,ids,len(p))))
    assert dig.hexdigest() in Path('logs/items').read_text()
    print('independently verified',len(flags),'exact boundaries',dig.hexdigest(),'targets',int(n1.sum()),flush=True)
    dump('results/bj-features.csv',flags)
    out=calculate(flags,z,methods,breakdown(flags),'results/bj-lambada.csv')
    for x in out:
        if x['group'] in ('all','seen','not_seen','seen_nocase','not_seen_nocase','capital','not_capital','single','not_single') and x['method']=='repeat-1':
            print(x['group'],x['n'],*[round(float(x[y]),5) for y in ('rate','delta_vs_full','wins','losses','nll_diff_vs_full')],flush=True)
    # Separate NLL contributions from flipped decisions and all other cases.
    j=methods.index('repeat-1')
    extra=[]
    for tag in ['all','seen','not_seen']:
        sel=breakdown(flags)[tag]
        for u in [0,1]:
            for v in [0,1]:
                part=sel&(z[:,0,4]==u)&(z[:,j,4]==v)
                w=z[part]
                extra.append(dict(group=tag,full_was_correct=u,extrap_correct=v,n=int(part.sum()),tokens=int(n1[part].sum()),
                    contribution_nll=(w[:,j,0]-w[:,0,0]).sum()/n1[sel].sum(),mean_word_gain=(w[:,0,0]-w[:,j,0]).mean() if len(w) else ''))
    dump('results/bj-flips.csv',extra)
if __name__=='__main__':source_audit()
