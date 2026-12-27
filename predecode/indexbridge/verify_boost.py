"""Check the supplied exact counterexamples without SciPy and run the offline page script."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,subprocess
from critical_check import compositions,neighbors,supp
def verify():
 total=0
 for case in json.loads(Path('consistent_lp.json').read_text()):
  v=case['v'];m=case['m'];pts=list(compositions(v,m))
  assert [list(x) for x in pts]==case['points']
  cols={x:Counter() for x in pts}
  missed=F(0);Z=F(0)
  for choice in case['selectors']:
   w=F(choice['w']);Z+=w
   assert w>0
   f=dict(zip(pts,choice['colors']))
   for x in pts:
    assert x[f[x]]>0
    cols[x][f[x]]+=w
   for y in neighbors(v,m,1,f).values():
    missed+=w*(v-sum(t for _,t in Counter(y.values()).most_common(2)))
  assert Z==1 and missed==F(case['miss'])
  assert missed<case['consistent']
  for x in pts:
   for j in range(v):
    assert cols[x][j]==F(x[j],m)
    total+=1
 print('Verified exact rational marginals',total)
if __name__=='__main__':
 verify()
 subprocess.run(['node','boost_check.js'],check=True)
