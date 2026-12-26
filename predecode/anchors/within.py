from consensus import *
def views(lang,split='validation',mname=None):
    f=np.load('cache/embed_'+(mname or lang)+'_'+lang+'_massive_'+split+'.npz')
    ids,txt=get(split,lang,len(f['ids']))
    assert np.array_equal(ids,f['ids'])
    V=f['vec'][:,int(mname=='multi' or lang=='en')]
    rng=np.random.default_rng(625813+sum(map(ord,lang)))
    p=rng.permutation(len(V))
    raw=V[p]@V[p].T
    G,L=features([txt[j] for j in p])
    return raw,G,L,ids[p]
def pilot_mono(langs=('ru','zh-CN')):
    K,H,M,Y=views('en')
    start=time.monotonic()
    for lang in langs:
        N,G,L,X=views(lang)
        for k in ('std','stdpos','squared','top25','lex','mix','mult'):
            ref1=transform(K,'squared');ref2=transform(N,'squared')
            if k=='lex':a,b=G,H
            elif k=='mix':a,b=G+ref2,H+ref1
            elif k=='mult':a,b=G*ref2,H*ref1
            else:a,b=transform(N,k),transform(K,k)
            p=blind(a,b)
            wx=assess(p,X,Y)
            v=blind(a,b,L,M);acc=assess(v,X,Y)
            print(lang,k,round(wx,2),round(acc,2),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':pilot_mono()
