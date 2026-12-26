"""Small sufficient statistics for a distribution over all visible word proposals."""
from phrase_data import *
import math

def option_list(prefix,sims,prior):
    occurrences=spans(prefix)
    words=list(dict.fromkeys(w for i,j,w in occurrences))
    stats=[]
    for w in words:
        positions=[i for i,j,v in occurrences if v==w]
        similarities=[float(sims[i-1]) if i else 0. for i in positions]
        matches=[]
        for i in positions:
            width=0
            while width<min(16,i) and prefix[i-1-width]==prefix[-1-width]:width+=1
            matches.append(width)
        last=positions[-1]
        cache=math.log(sum(math.exp(20.*v) for v in similarities))
        stats.append([cache,len(positions),max(similarities),similarities[-1],len(prefix)-last,
             len(w),max(matches),float(prior[w[0]]),positions[0]])
    return dict(words=words,stats=stats)

def branches_on_path(frame,seq,lex):
    import torch as t
    n=len(seq)
    symbols=t.from_numpy(BOUND)
    b=frame.masked_fill(~symbols,-1.).argmax(1).tolist()
    actual=list(seq)+[b[-1]]
    remaining=frame.clone()
    remaining[t.arange(n+1),t.tensor(actual)]=-1.
    rivals=remaining.amax(1).tolist()
    conflicts=[]
    for i,chosen in enumerate(actual):
        require=set()
        for word in lex['words']:
            if len(word)<i or tuple(word[:i])!=tuple(seq[:i]):continue
            u=word[i] if len(word)>i else b[i]
            if u!=chosen:require.add(u)
        conflicts.append([(u,float(frame[i,u])) for u in sorted(require)])
    return dict(boundary_path=b,boundary_mass=float(frame[n,symbols].sum()),
                strongest_other=rivals,competitors=conflicts)
