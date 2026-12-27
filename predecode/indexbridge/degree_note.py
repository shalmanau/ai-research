"""Small cube counterexample to charge-by-stars in dimension three."""
import itertools as it
import json
from pathlib import Path
directions=(1,2,4)
def sign(p):
    if len(set(p))<len(p):return 0
    return (-1)**sum(x>y for i,x in enumerate(p) for y in p[i+1:])
def terms(a):
    for x,y,z in it.permutations(directions):
        yield sign((x,y,z))*sign((a[0],a[x],a[x+y],a[7]))
def all_local(a):
    for i in range(8):
        if len({a[i],a[i^1],a[i^2],a[i^4]})==4:return False
    for bit in directions:
        for side in (0,bit):
            if len({a[i] for i in range(8) if i&bit==side})==4:return False
    return True
if __name__=="__main__":
    a=(3,2,3,2,1,1,0,0)
    assert all_local(a) and sum(terms(a))==-1
    n=m=0
    for row in it.product(range(4),repeat=8):
        if len(set(row))!=4 or not all_local(row):continue
        n+=1
        if sum(terms(row)):m+=1
    out=dict(checked=4**8,surjective_star_face_pass=n,nonzero=m,example=a,terms=list(terms(a)))
    print(out)
    Path('degree_note.json').write_text(json.dumps(out,indent=2))
