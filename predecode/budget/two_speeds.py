"""Independent finite difference check for the lower bound in elastic.md. Standard library only."""
import math,csv
def f(x):return 1/math.sqrt(1+x*x)
def solve(n):
    u=[0.]
    for _ in range(2*n):u.append(u[-1]+f(u[-1])/(2*n))
    def reader(skip):
        v=0.
        for j in range(n):v+=(f(u[j*skip])+f(v))/(2*n)
        return v
    sync=reader(2);clip=reader(1)
    return dict(n=n,first=u[-1],sync=sync,clip=clip,sync_gap=abs(sync-u[-1]),clip_gap=clip-u[-1],
                sync_logit=sync*f(sync),clip_logit=clip*f(clip))
def literal(n):
    # The scale factors are 2n and n. Residual contributions are not scaled.
    c=math.sqrt((math.sqrt(5)-1)/2)
    assert abs(c-f(c))<1.e-14
    def kv(v):return v[0]/math.hypot(*v)
    a=[2*n,2*n*(f(c)-c)];b=[n,n*(f(c)-c)];z=b.copy()
    keys=[]
    for i in range(2*n):
        keys.append(kv(a));a[1]+=keys[-1]
    for i in range(n):
        b[1]+=.5*(keys[i*2]+kv(b));z[1]+=.5*(keys[i]+kv(z))
    return a[1]/(2*n),b[1]/n,z[1]/n
def check():
    table=[solve(2**j) for j in range(19)]
    for r in table[:11]:
        xs=literal(r['n'])
        assert max(abs(r[k]-v) for k,v in zip(('first','sync','clip'),xs))<1.e-13
    bound=math.exp(-.5)/(48*(2**1.5))
    assert bound>.0044
    for r in table[6:]:
        assert r['clip_gap']>bound and r['sync_gap']<.1/r['n']
    for a,b in zip(table[12:-1],table[13:]):assert 1.99<a['sync_gap']/b['sync_gap']<2.01
    with open('results/bi-two-speeds.csv','w') as stream:
        w=csv.DictWriter(stream,fieldnames=table[0]);w.writeheader();w.writerows(table)
    print('asymptotic lower bound',bound)
    for r in table[-2:]:print(r)
if __name__=='__main__':check()
