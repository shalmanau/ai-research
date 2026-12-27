"""Exact agreement of isolated lexical scorer with the vectorized control."""
from lexical_service import Text,Expansion,FIXED,np,Service,pack_index
from compression import factors,scalar
from bridge import unit,Z
def run():
 rng=np.random.default_rng(515944)
 n=288
 docs=[' '.join('text'+str(v) for v in indices) for indices in rng.integers(0,2000,(n,24))]
 ids=list(map(str,range(n)))
 query=[' '.join(text.split()[:4]) for text in docs[:15]]
 t=Text(docs,query,True)
 ps=Expansion(t)
 ref=t.feedback()
 predicted=np.stack([ps.score(q,FIXED) for q in query])
 assert np.max(abs(predicted-ref))<1.e-6
 assert ps.score('qibvktjfnz',FIXED) is None
 x=unit(rng.normal(size=(n,384)))
 blob=pack_index(ids,docs,x,'principal2',t)
 assert len(blob)==16*n+128+39
 service=Service(ids,docs,blob,t)
 assert service.extra_bytes==n*64*4
 received=np.stack([service.score(q) for q in query])
 decoded=scalar(factors(x)[1][:,:64],2).read()
 expected=Z(t.b)+Z((t.b@decoded)@decoded.T)
 assert np.max(abs(received-expected))<2.e-5
 print('Lexical expansion and 2-bit factor match reference.')
if __name__=='__main__':run()
