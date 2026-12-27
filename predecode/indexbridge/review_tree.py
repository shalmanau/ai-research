"""Finite witness checks for mask optimization and pathwise calls. No imports from guard."""
from fractions import Fraction as F
from functools import lru_cache
import heapq,itertools,json
from pathlib import Path
@lru_cache(None)
def trees(n,h):
 if n==0:return ((),)
 if not h:return ()
 return tuple((left,)+right for i in range(1,n+1)
              for left in trees(i-1,h-1)
              for right in trees(n-i,h))
def weights(d):
 return [F(1-d)/(1+d)*(d/(1+d))**i for i in range(18)]
def bestshape(w,n,h):
 out=[]
 queue=[(-w[0],(1,))]
 while len(out)<n:
  neg,path=heapq.heappop(queue)
  out.append((path,-neg))
  child=path+(1,)
  if len(path)<h:heapq.heappush(queue, (neg*w[0],child))
  j=path[-1]
  sib=path[:-1]+(j+1,)
  heapq.heappush(queue,(neg*w[j]/w[j-1],sib))
 return out
def compare():
 count=comps=0
 for d in (F(1,8),F(1,3),F(1,2),F(3,4),F(19,20)):
  w=weights(d)
  @lru_cache(None)
  def score(t):
   return sum(a*(1+b) for a,b in zip(w,sorted(map(score,t),reverse=True)))
  for n in range(1,9):
   for h in range(1,5):
    values=[score(t) for t in trees(n,h)]
    mask=bestshape(w,n,h)
    assert max(values)==sum(val for p,val in mask)
    for p,val in mask:
     for sub in (p[1:],p[:-1]):
      if len(sub):assert dict(mask)[sub]>val
     for i,x in enumerate(p):
      if x>=2:assert dict(mask)[p[:i]+(x-1,)+p[i+1:]]>val
    comps+=len(values);count+=1
 return dict(tests=count,shapes=comps)
def ends(mask,tape):
 e=[]
 for i in range(len(tape)):
  j=i
  while j<len(tape) and tape[i:j+1] in mask:
   j+=1
  e.append(min(j+1,len(tape)))
 return e
def calls(mask,tape):
 e=ends(mask,tape)
 dest=0
 out=[]
 while dest<len(tape):
  dest=e[dest]
  out.append(dest)
 return tuple(out)
def monotone():
 all_masks=set()
 for d in (F(1,8),F(1,3),F(1,2),F(3,4),F(19,20)):
  for l in (2,3,5):
   path=bestshape(weights(d),12,l)
   for i in range(1,13):
    all_masks.add(frozenset(p for p,val in path[:i]))
 count=0
 for tape in itertools.product((1,2,3,4,99),repeat=5):
  for mask in all_masks:
   e=ends(mask,tape)
   assert e==sorted(e)
   count+=1
 # Strictly nested masks can fail without suffix closure
 a={(1,),(1,2),(1,2,2)}
 b=a|{(2,)}
 seq=(2,1,2,2,99)
 x=calls(a,seq);y=calls(b,seq)
 assert x==(1,5) and y==(2,4,5)
 return dict(masks=len(all_masks),path_comparisons=count,small=x,large=y)
if __name__=='__main__':
 result=dict(optimum=compare(),path=monotone())
 Path('review_tree.json').write_text(json.dumps(result,indent=2))
 print(result)
