from mix import *
def splitview(lang,ix):
    f=np.load('cache/embed_'+lang+'_'+lang+'_massive_test.npz')
    ids,txt=get('test',lang,len(f['ids']))
    assert np.array_equal(ids,f['ids'])
    V=f['vec'][:,int(lang=='en')]
    rng=np.random.default_rng(625813+sum(map(ord,lang))+ix)
    p=rng.permutation(np.arange(ix*512,(ix+1)*512))
    raw=V[p]@V[p].T;G,L=features([txt[j] for j in p])
    return raw,G,L,ids[p]
def evaluate_blend():
    results=[]
    for ix in range(3):
        for l in ['ru','zh-CN']:
            print(ix,l,flush=True)
            a,b=splitview(l,ix),splitview('en',ix)
            ps,z=blend(a,b)
            scores=[assess(p,a[-1],b[-1]) for p in ps]
            results.append(dict(lang=l,cohort=ix,lex=scores[0],sem=scores[1],mix=scores[2],chosen=int(np.argmax(z)),selected=scores[np.argmax(z)]))
            with open('results/mix.csv','w') as f:
                w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':evaluate_blend()
