"""The worst-case gap of nested prompt lookup decoders. No tokenizer/model dependencies."""
from guard.certificate import Guard,needed,spine,unspine,covers,verify
def table(w,rows=12,anchors=16,digits='012',case='shift'):
    a,c,d=digits
    if w<3 or len(set(digits))!=3 or not digits.isdigit() or min(rows,anchors)<1:raise ValueError('table')
    line=a*(w-1)+c+'\n'
    pad=d*w+'\n'
    one=a+d*(w-1)+'\n';two=a+a+d*(w-2)+'\n';init=d*(w-1)+c+'\n'
    if case=='shift':prefix=pad+one+two+init+line+pad+line*anchors
    elif case=='boundary':prefix=pad+one+two+init+line[:-1]+'|'+pad+line*anchors
    elif case=='clean':prefix=line*(anchors+6)
    elif case=='shuffle':prefix=init+line*4+pad+one+two+pad+line*(anchors-3)
    elif case=='replace':prefix=pad+one+two+init+line+line+line*anchors
    elif case=='move':prefix=pad+init+line*2+one+two+pad+line*(anchors-1)
    else:raise KeyError(case)
    assert len(prefix)==(anchors+6)*(w+1)
    return prefix,line*rows
def pld(seq,w,n=2,first=True):
    """First matching context, beginning with the longest allowable one."""
    for k in range(min(n,len(seq)-1),0,-1):
        ids=range(0,len(seq)-k) if first else range(len(seq)-k-1,-1,-1)
        for i in ids:
            if seq[i:i+k]==seq[-k:]:return tuple(seq[i+k:i+k+w])
    return ()
def cost(prompt,answer,width,n=2,first=True):
    x=tuple(prompt);y=tuple(answer)
    ends=[];k=0
    while k<len(y):
        q=pld(x+y[:k],width,n,first)
        k+=len(verify(spine(q),y[k:]));ends.append(k)
    return ends
def safe_chain(g,q):
    """Offer one single path instead of incorporating an incompatible second branch."""
    if g.credit==0:
        g._open()
        must=needed(g.tail,g.limit-len(g.y),g.eos)
        if not covers(q,must):return must
    return q
def protected(prompt,answer,w,n=2,first=True):
    x=tuple(prompt);y=tuple(answer)
    g=Guard(lambda prefix:spine(pld(x+prefix,w,n,first)),w+1,len(y),initial=0,cap=None)
    kept=[]
    while not g.closed:
        k=len(g.y)
        q=spine(pld(x+tuple(g.y),w+1,n,first))
        provide=g.plan(safe_chain(g,q))
        kept.append(provide!=q)
        g.commit(verify(provide,y[k:]))
    return [s.end for s in g.steps],g.ref_ends,sum(kept)
def run(w,rows,anchors,digits,case,n=2,first=True):
    prompt,answer=table(w,rows,anchors,digits,case)
    a=cost(prompt,answer,w,n,first);b=cost(prompt,answer,w+1,n,first)
    c,ref,changes=protected(prompt,answer,w,n,first)
    assert a==ref and len(c)<=len(a)
    for j in range(len(c)):assert c[j]>=a[j]
    assert len(b)<=1+w*(len(a)-1)
    if case=='shift' and n==2 and first:
        assert (len(a),len(b),len(c))==(rows,1+w*(rows-1),rows),(w,rows,digits,len(a),len(b),len(c))
    return dict(width=w,rows=rows,anchors=anchors,digits=digits,condition=case,ngram=n,first=int(first),
                tokens=len(answer),base=len(a),wide=len(b),safe=len(c),repaired=changes)
if __name__=='__main__':
    import csv
    rows=[]
    for w in [3,4,5,6,8,10,12,16,24,32]:
        for m in [1,2,3,7,12,31]:
            for d in ['012','714','842']:
                for case in ['shift','clean','shuffle','replace','move']:
                    for n,f in [(2,True),(2,False),(8,True)]:
                        v=run(w,m,6,d,case,n,f)
                        rows.append(v)
                        if w==10 and m==12 and d=='012' and n==2:print(v,flush=True)
    with open('results/cb-counter.csv','w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('passed',len(rows))
