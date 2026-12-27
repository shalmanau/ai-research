"""Brute-force three-path laws on a compressed boundary template."""
from itertools import product,combinations_with_replacement
from collections import defaultdict
import numpy as np
W=list(product([0,1],repeat=4))
def phi(s):
 return [int(all(t==c for t in s[i:j])) for i in range(4) for j in range(i+1,5)
         for c in ([1] if j-i<=2 else [0,1]) if (i,j)!=(1,3)]
def hit(s):return int(s[0]*s[1] or s[3])
def show(x):return ''.join(map(str,x))
def main():
 labels={}
 for n in range(2,5):
  for g in combinations_with_replacement(W,n):
   key=tuple(np.array([phi(s) for s in g]).sum(0))+(n,)
   pair=sum(s[1]*s[2] for s in g)
   total=sum(hit(s) for s in g)
   for prev,p,t in labels.get(key,[]):
    if p!=pair and t!=total:
     print(n,list(map(show,prev)),p,t,list(map(show,g)),pair,total);return
   labels.setdefault(key,[]).append((g,pair,total))
if __name__=='__main__':main()
