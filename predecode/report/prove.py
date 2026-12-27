#!/usr/bin/env python3
"""Check an acceptance impossibility certificate using only Python's standard library.

Example from the predecode directory:
    python report/prove.py data/dilocal/di-evidence-three.npz

A file contains observed binary32 logits, not already normalized probabilities. No
network or numerical library is needed. This verifies the inequalities conditional
on the observations. See ghost.py and intsafe/forced.py to rerun inference.
"""
from pathlib import Path
import ast,zipfile,sys,struct,hashlib,math
from fractions import Fraction as F
from functools import lru_cache

BITS=176
U=1<<BITS
POWER=42
N=1<<POWER
def check(ok):
    if not ok:raise ValueError('inconsistent certificate')
def arrays(path):
    ret={}
    allowed={'document':'<i8','offered':'<i4','p':'<f4','q':'<f4','K':'<f4'}
    with zipfile.ZipFile(path) as a:
        check(sorted(a.namelist())==sorted(k+'.npy' for k in allowed))
        for name,dt in allowed.items():
            f=a.getinfo(name+'.npy');check(f.file_size<=2000000)
            raw=a.read(f)
            check(raw[:8]==b'\x93NUMPY\x01\x00')
            head=10+int.from_bytes(raw[8:10],'little');check(head<512)
            d=ast.literal_eval(raw[10:head].decode('ascii'))
            check(not d['fortran_order'] and d['descr']==dt)
            ret[name]=(d['shape'],raw[head:])
    n=ret['offered'][0][0];v=49152
    check(n in (3,8))
    for k,s in [('document',()),('offered',(n,)),('q',(v,)),('p',(v,)),('K',(n,v))]:
        check(ret[k][0]==s and len(ret[k][1])==math.prod(s)*int(allowed[k][-1]))
    doc=struct.unpack('<q',ret['document'][1])[0]
    idx=list(struct.unpack('<%di'%n,ret['offered'][1]))
    mat=ret['K'][1]
    return doc,idx,ret['q'][1],ret['p'][1],[mat[j*v*4:(j+1)*v*4] for j in range(n)]
@lru_cache(maxsize=180000)
def exponential(x):
    # Every binary32 is exactly representable in binary64; no floating operation
    # below constructs a logit difference, a power, an exponential, or a sum.
    check(-100<=x<=100)
    a,b=x.as_integer_ratio()
    t=N*b
    # (1+x/N)^N <= exp(x) <= (1-x/N)^(-N). Use integer lower and upper
    # dyadic enclosures with 176 fractional bits and outward rounding.
    lo=(U*(t+a))//t
    hi=(U*t+t-a-1)//(t-a)
    for _ in range(POWER):
        lo=(lo*lo)>>BITS
        hi=(hi*hi+U-1)>>BITS
    check(0<lo<=hi)
    return lo,hi
def probabilities(raw,idx,conditional=False):
    check(len(raw)==4*49152)
    logits=struct.unpack('<49152f',raw)
    if conditional:terms=(logits[j] for j in idx)
    else:terms=logits
    lower=upper=0
    for x in terms:
        a,b=exponential(x);lower+=a;upper+=b
    return [(F(exponential(logits[i])[0],upper),F(exponential(logits[i])[1],lower)) for i in idx]
def digits(x,high=False):
    s=10**12
    y=x.numerator*s
    a=(y+(x.denominator-1 if high else 0))//x.denominator
    return '%d.%012d'%(a//s,a%s)
def certify(path,verbose=True):
    doc,idx,qr,pr,rows=arrays(path)
    n=len(rows)
    qlog=struct.unpack('<49152f',qr)
    check(sorted(range(len(qlog)),key=lambda i:(-qlog[i],i))[:n]==idx)
    check(n!=3 or doc==2013 and idx==[282,288,346])
    if verbose:
        print('document',doc,'IDs',idx,'| draft support',3 if n==3 else 49152,'| target support',49152,flush=True)
    q=probabilities(qr,idx,n==3)
    p=probabilities(pr,idx)
    K=[probabilities(raw,idx) for raw in rows]
    A=[min(q[i][0],K[i][i][0]) for i in range(n)]
    B=[p[i][1] for i in range(n)]
    forced=sum(max(F(0),a-b) for a,b in zip(A,B))
    all3=sum(A)
    Kmax=max(sum(x[1] for x in v) for v in K)
    gap=all3-max(Kmax,sum(B))
    if verbose:
        for i,k in enumerate(idx):
            print('ID %d  accepted >= %s  desired <= %s'%(k,digits(A[i]),digits(B[i],True)))
        print('accepted mass of subset >=',digits(all3))
        print('desired mass of subset <=',digits(sum(B),True))
        print('maximum measured verifier mass of subset <=',digits(Kmax,True))
        if gap>0:print('forced TV from every mixture of these rows and reference >=',digits(gap))
        print('forced TV from the reference, any rejection policy >=',digits(forced))
    if n==3:
        check(gap>F(55366,10**6) and forced>F(11345,10**5))
    return dict(document=doc,terms=n,accepted_lower=digits(all3),subset_p_upper=digits(sum(B),True),
                verify_upper=digits(Kmax,True),any_mixture_lower=digits(max(F(0),gap)),forced_lower=digits(forced),
                forced_indices='|'.join(str(k) for k,a,b in zip(idx,A,B) if a>b),
                receipt=hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':
    files=[Path(s) for s in sys.argv[1:]]
    if not files:files=sorted(Path('data/dilocal').glob('di-evidence-*.npz'))
    if not files:raise SystemExit('Pass a path to di-evidence-three.npz or di-evidence-full.npz.')
    for f in files:
        print(f,flush=True);proof=certify(f);print('SHA-256',proof['receipt'])
