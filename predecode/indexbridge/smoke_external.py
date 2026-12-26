"""One-thread local checks. Schema only on real corpora. Algebra on tiny artificial inputs."""
from pathlib import Path
import types,sys
def run():
 scratch=types.ModuleType('standalone_local_test')
 sys.modules[scratch.__name__]=scratch
 src=Path('hosted_external.py').read_text().replace('CPU_WORKERS=4','CPU_WORKERS=1')
 exec(compile(src,'hosted_external.py','exec'),scratch.__dict__)
 h=scratch
 assert h.CPU_WORKERS==1
 h.base=Path('../cache')
 for task in ('scidocs','doris'):
  data=h.public_data(task)
  print(data['meta'],flush=True)
 n=152
 docs=['sentence shared words and token '+str(i) for i in range(n)]
 queries=['sentence 3','token 8','absent']
 data=dict(docs=docs,queries=queries,titles=['sentence']*n,candidates=[h.np.arange(n)]*3,
           truth=[{3:1.},{8:1.},{101:1.}],meta=dict(queries=3,documents=n,dataset='scidocs'))
 trial=h.ExternalRanking(data)
 text=h.Text(docs,queries,True,data['titles'])
 excluded=h.blocks(docs)
 h.fixed_lexical(trial,data,text,excluded)
 lm=h.LM('mini')
 bank=h.encode(lm,dict(docs=docs[:1],queries=queries),256)
 rng=h.np.random.default_rng(9987)
 x=h.unit(rng.standard_normal((n,384)).astype('f'))
 h.dense_reference(trial,text,'mini',x,bank['queries'])
 h.retained_index(trial,text,'mini',x,excluded)
 assert len(trial.tops)==14
 print('tiny fixed control formulas pass',len(trial.tops))
if __name__=='__main__':run()
