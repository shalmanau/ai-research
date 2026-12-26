"""Small input, ranking and cost checks for the query-conditioned window experiments."""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from span_inputs import Packing,choose,documents,VARIANTS
from span_score import reorder,choose as weight,quality
from bridge import unit,select
from judge import Judgments,PART
def run():
 points={'apple':[2,4,43],'berry':[3,15],'date':[37]}
 weights={'apple':2.,'berry':1.,'date':2.5}
 i=choose(50,9,[],points,weights)
 assert i==(35,44),i
 j=choose(50,9,[i],points,weights)
 assert j==(0,9),j
 empty=choose(8,10,[],points,weights)
 assert empty==(0,8) and choose(8,10,[empty],points,weights) is None
 doc='Title goes here. '+('noise '*30)+' One important apple '+('noise '*200)+' Somewhere else is berry and red fruit.'
 for key,model in [('mini','all-MiniLM-L6-v2'),('e5','multilingual-e5-small')]:
  tok=Tokenizer.from_file(str(Path('../cache')/model/'tokenizer.json'))
  titles=['Title goes here.','']+['']*90
  texts=[doc,'plain.']+['Nothing to see here.']*90
  p=Packing(key,tok,texts,titles,['apple berry','nothing','plain'])
  packed,where,hits=p.pack(0,0,'pack')
  plain,_,single=p.pack(0,0,'one')
  no,where2,_=p.pack(0,0,'masked')
  assert np.array_equal(where,where2) and len(no)<len(packed)<=64
  assert hits>single and where[0,1]<=where[1,0]
  assert 'apple' in tok.decode(packed).casefold() and 'berry' in tok.decode(packed).casefold()
  assert all(s not in tok.decode(no).casefold() for s in ('apple','berry'))
  assert p.pack(0,0,'random')[0]==p.pack(1,0,'random')[0]
  assert 2<=len(p.pack(2,1,'masked')[0])<=6
  print(key,'selected',where.tolist(),'sizes',len(packed),len(plain),len(no))
 r=np.random.default_rng(411)
 n,d,m=580,24,PART+42
 x=unit(r.standard_normal((n,d)).astype('f'));q=unit(r.standard_normal((m,d)).astype('f'))
 ids=select(x,2,444091)
 a=unit(r.standard_normal((len(ids),d)).astype('f'))
 text=['word'+str(i%50)+' content '+str(i%15) for i in range(n)]
 queries=['word'+str(i%50)+' phrase' for i in range(m)]
 s=documents(text,queries,x,q,a)
 assert np.array_equal(s['top100'][:,:,:4],s['did'][s['map']])
 z=Judgments(list(range(n)),[{i:1} for i in range(m)])
 f=s['stage'][0];order=s['top100'][0];h=r.standard_normal(f.shape).astype('f')
 a,w=weight(z,f,order,h,4)
 z.G[PART:]=0
 assert (a,w)==weight(z,f,order,h,4)
 assert np.array_equal(order,reorder(f,order,h,4,0.))
 assert np.array_equal(order[:,2:],reorder(f,order,h,2,1.)[:,2:])
 print('Rank, anchoring and hidden-label checks passed.')
if __name__=='__main__':run()
