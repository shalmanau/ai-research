"""Generate anonymized mappings on the new training split, never using class labels."""
from consensus import *
from official import trainpair,texts
NATIVE=['ru','zh-CN','ja','ar','ko','tr','pl','hi','he','id']
HELP=['de','es','fr','nl','pt','it']
D=Path('results/routes');D.mkdir(exist_ok=True,parents=True)
def auxiliaries(v,i):
    # The helper corpora have the English inventory; hide the permutation from the aligner.
    for j,lang in enumerate(HELP):
        ids,rows=texts(lang)
        idx={a:k for k,a in enumerate(ids)}
        order=np.random.default_rng(815925+731*j+11*i).permutation(len(v))
        yield features([rows[idx[v[z]]] for z in order])
def consensus(ref,mats):
    H,M=ref
    gs=[H];ls=[gaussian(M[:,None]).ravel()]
    for z in mats:
        p=compute((z,ref))
        g,l=project((z[0],gaussian(z[1][:,None]).ravel()),p)
        gs.append(g);ls.append(l)
    return makegraph(gs,ls,[4.]+[1.]*(len(gs)-1))
def routes(i,r):
    t0=time.monotonic()
    _,en,_,ids=trainpair('ru',i,r)
    ref=features(en)
    merged=consensus(ref,auxiliaries(ids,i))
    for l in NATIVE:
        x,y,u,v=trainpair(l,i,r)
        assert np.array_equal(v,ids) and en==y
        P=compute((features(x),merged))
        ix=P.argmax(1);pred=v[ix]
        d=dict(source=u,target=v,P=P,pred_ids=pred,confidence=P.max(1))
        np.savez_compressed(D/f'{l}_{i}_{r}.npz',**d)
        print(i,r,l,round(100*(pred==u).sum()/np.isin(u,v).sum(),2),round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':
    for r in (1.,.8):
        for i in range(3):routes(i,r)
