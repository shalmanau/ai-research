"""Strong lexical controls. A canonicalizer uses a visible list at inference; a static edit does not."""
from codebook import *

def ranks(n=128):
    d=load('train',n)
    counts=np.bincount(d['x'][d['mask']],minlength=V)
    return [[int(v) for v in sorted(p,key=lambda u:(-counts[u],u))] for p in NAMES['train']]

def canonical(x,ranked,use_gender=True):
    # Complete a partial injection to a bijection by closing disjoint paths.
    names=visible_names(x)
    sources=list(dict.fromkeys(int(x[j]) for j in names))
    table={}
    supply=[list(q) for q in ranked]
    if not use_gender:supply=[list(sum(zip(*supply),()))]
    occupied=set(int(v) for v in x)-set(sources)
    for old in sources:
        available=supply[GENDER[old] if use_gender else 0]
        while available and available[0] in occupied:available.pop(0)
        if not available:return np.arange(V)
        table[old]=available.pop(0)
    inv={b:a for a,b in table.items()}
    for end in set(inv)-set(table):
        start=end
        while start in inv:start=inv[start]
        table[end]=start
    assert set(table)==set(table.values())
    perm=np.arange(V)
    for old,new in table.items():perm[old]=new
    return perm
@t.inference_mode()
def canonical_eval(c,d,alias=True,use_gender=True):
    ranked=ranks()
    xs=d['alias' if alias else 'x']
    perms=np.stack([canonical(x[:n],ranked,use_gender) for x,n in zip(xs,d['len'])])
    rows=[]
    for start,b in slices(tensorize(d),12):
        x=b['alias' if alias else 'x']
        y=b['alt' if alias else 'label']
        p=t.from_numpy(perms[start:start+len(x)])
        canon=p.gather(1,x)
        q=b['len']-1
        z=c.base.logp(c.base(canon),canon,q[:,None])[:,0]
        lp=z.gather(1,p)
        r=target_table(lp,b,x,y)
        r['p_answer']=takeh(lp,y).exp()
        r['p_cands']=r['p_answer']+takeh(lp,r['other']).exp()
        rows.append(r)
    return join(rows)
def reset_rows(codes,kind,center,scale):
    wi=codes.w.float().clone()
    wo=codes.w.float().clone()
    names=codes.rows
    groups=codes.gender
    means=codes.means[center][groups]
    ca=codes.w[names]
    r=ca-t.stack([ca[groups==cl].mean(0) for cl in range(2)])[groups]
    if kind=='recenter':
        wi[names]=wo[names]=(means+scale*r).float()
    elif kind=='freqswap':
        top=t.cat([rank[:codes.k//2] for rank in codes.ranked])
        wi[top]=wo[top]=ca.float()
        wi[names]=wo[names]=codes.w[top].float()
    elif kind=='scale':
        wi[names]=wo[names]=(scale*ca).float()
    elif kind=='zero':
        wi[names]=wo[names]=means.float()
    elif kind=='topresid':
        top=t.cat([rank[:codes.k//2] for rank in codes.ranked])
        h=codes.w[top]
        v=h-t.stack([h[groups==cl].mean(0) for cl in range(2)])[groups]
        wi[names]=wo[names]=(means+scale*codes.radius*F.normalize(v)).float()
    else:raise KeyError(kind)
    return wi,wo
