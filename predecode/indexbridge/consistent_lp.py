"""Small upper-star negative control with exact target marginal constraints."""
from critical_check import *
def solve(v,m):
 import numpy as np
 from scipy.optimize import linprog
 from scipy.sparse import csr_matrix
 pts=list(compositions(v,m))
 entries=[(x,i) for x in pts for i in supp(x)]
 choices=list(itertools.product(*(supp(x) for x in pts)))
 miss=[];columns=[]
 for j,color in enumerate(choices):
  f=dict(zip(pts,color))
  A=sum(len(y)-sum(t for _,t in Counter(y.values()).most_common(2)) for y in neighbors(v,m,1,f).values())
  miss.append(A)
  columns.append([f[x]==i for x,i in entries])
 a=csr_matrix(np.array(columns,dtype='d').T)
 b=np.array([x[i]/m for x,i in entries])
 fit=linprog(miss,A_eq=a,b_eq=b,bounds=(0,None),method='highs',options={'threads':1})
 assert fit.success
 used=np.flatnonzero(fit.x>1e-8)
 weights=[F(float(fit.x[j])).limit_denominator(10**7) for j in used]
 assert sum(weights)==1
 for x,i in entries:
  assert sum(a for a,j in zip(weights,used) if choices[j][pts.index(x)]==i)==F(x[i],m)
 res=dict(v=v,m=m,possible=len(choices),miss=str(sum(a*miss[j] for j,a in zip(used,weights))),consistent=math.comb(m+v-3,v-3),points=pts,selectors=[dict(w=str(a),colors=choices[j]) for j,a in zip(used,weights)])
 print(v,m,res['miss'],res['consistent'],len(used))
 return res
if __name__=='__main__':
 results=[solve(3,3),solve(3,4),solve(4,2)]
 Path('consistent_lp.json').write_text(json.dumps(results))
