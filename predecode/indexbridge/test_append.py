"""Independent dense test of four-bit growth, including old file permutation."""
from retired_append import append,pack_index,Code,HEADER,Text,unit
from growth import LexicalFit
from append_score import topic_groups
import numpy as np
def run():
 rng=np.random.default_rng(998573)
 n=282
 docs=[' '.join('topic'+str(i) for i in row) for row in rng.integers(0,800,(n,24))]
 ids=list(map(str,range(n)))
 t=Text(docs,[],True)
 tf=t.tfidf(t.tf)
 groups,mask=topic_groups(tf,np.arange(n),485801)
 assert 0<mask.sum()<n
 assert not set(groups[mask])&set(groups[~mask])
 x=unit(rng.normal(size=(n,384)))
 old=np.flatnonzero(~mask);new=np.flatnonzero(mask)
 archive=pack_index([ids[j] for j in old],[docs[j] for j in old],x[old],'principal4')
 grown,state=append(ids,docs,[ids[j] for j in old],archive,extras=True)
 assert len(grown)==64*n+256+HEADER
 raw=Code(len(old),128,4,'scalar',archive[HEADER:])
 reference=LexicalFit((tf@tf.T).toarray(),mask)
 methods,_,_=reference.complete(raw)
 assert np.max(abs(state[3]-methods['mean'][new]))<1.e-9
 assert np.max(abs(state[4]-methods['norm'][new]))<1.e-9
 order=rng.permutation(n)
 alternate=append([ids[j] for j in order],[docs[j] for j in order],[ids[j] for j in old],archive)
 def rows(blob):return np.frombuffer(blob[HEADER:-256],dtype='u1').reshape(-1,64)
 assert np.array_equal(rows(grown)[order],rows(alternate))
 assert np.array_equal(rows(grown)[old],rows(archive))
 assert grown[-256:]==archive[-256:]
 try:append(ids,docs,[ids[j] for j in old[::-1]],archive)
 except ValueError:pass
 else:raise AssertionError('order check failed')
 print('4-bit append, row order, old bits, dense solution, checksum and grouping passed.')
if __name__=='__main__':run()
