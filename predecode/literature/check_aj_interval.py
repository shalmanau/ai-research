"""Validated Taylor integration for the *saved 9D system*, not the full LM.

Run at the repository root with python-flint==0.9.0. All model constants in
timer.json are read as decimal real numbers. No floating-point comparisons are
used to certify event signs. Times use an integer grid of millionths.
"""
from pathlib import Path
from hashlib import sha256
import json
import flint
from flint import ctx,arb,arb_mat

ctx.prec=144
ctx.threads=1
PATH=Path('reports/native/reduced/timer.json')
SHA='8fdededdc9c919f2965072c22ef7471db21faa64b574bd3da9c8b496166a8d61'
ORDER=12
N=9
I=range(N)
J=range(N-1)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def col(a):return arb_mat([[x] for x in a])
def vec(A,x):return (A*col(x)).entries()
def norm(x):return dot(x,x).sqrt()
def magnitude(x):return max(v.abs_upper() for v in x)
def sigmoid(x):
    # Evaluate monotone endpoints when value varies appreciably.
    def g(y):return 1/(1+(-y).exp())
    return g(x.lower()).union(g(x.upper())) if x.rad()>arb('1e-10') else g(x)
def ball(rad):return arb(0,rad.abs_upper())


def constants():
    data=PATH.read_bytes()
    assert sha256(data).hexdigest()==SHA
    raw=json.loads(data,parse_float=str)
    assert raw['width']==[4,4] and raw['D']==1536
    D=arb(raw['D'])
    e=arb(raw['epsilon'])
    mat=lambda name:arb_mat([[arb(x) for x in row] for row in raw[name]])
    R=mat('gram')
    assert all(raw['gram'][i][j]==raw['gram'][j][i] for i in I for j in I)
    # H^T H=R. Cholesky on the last eight coordinates, first row constant along the flow.
    H=arb_mat(N,N)
    for i in range(1,N):
        pivot=R[i,i]-sum(H[j,i]**2 for j in range(1,i))
        assert pivot>0
        H[i,i]=pivot.sqrt()
        for k in [0,*range(i+1,N)]:
            H[i,k]=(R[i,k]-sum(H[j,i]*H[j,k] for j in range(1,i)))/H[i,i]
    schur=R[0,0]-sum(H[j,0]**2 for j in range(1,N))
    assert schur>0
    H[0,0]=schur.sqrt()
    print("python-flint",flint.__version__,"bits",ctx.prec,"order",ORDER,"sha256",SHA)
    print("schur_sqrt",H[0,0].str(19))
    G=mat('gate');U=mat('up')
    c=[arb(1)]+[arb(0)]*8
    for _ in range(2):
        for start in (0,4):
            k=(dot(c,vec(R,c))/D+e).sqrt()
            a=[v/k for v in c]
            gate=vec(G,a); up=vec(U,a)
            assert magnitude(gate)<700
            for i in range(start,start+4):
                c[1+i]+=gate[i]*up[i]*sigmoid(gate[i])
    y=vec(H,c)
    r=norm(y)
    print("reference_radius",r.str(19))
    x=[v/r for v in y]
    P=H.inv()*D.sqrt()
    M=arb_mat([[H[i,j+1]/r for j in J] for i in I])
    # eps_eff in [0,64e] after scaling by alpha >= 1/8.
    return x,G*P,U*P,M,(64*e*D/(r*r)).abs_upper()


def evaluate(x,w,jac=False):
    r=(dot(x,x)+w).sqrt()
    assert r>0
    a=[v/r for v in x]
    g=vec(G,a);u=vec(U,a)
    if jac: assert magnitude(g)<700  # clip in native/flow.py is inactive throughout each tube
    s=list(map(sigmoid,g))
    v=vec(M,[u[i]*g[i]*s[i] for i in J])
    if not jac:return v
    T=arb_mat([[s[i]*(g[i]*U[i,j]+u[i]*(1+g[i]*(1-s[i]))*G[i,j]) for j in I] for i in J])
    T=M*T
    ta=vec(T,a)
    X=arb_mat([[((T[i,j]-ta[i]*a[j])/r).abs_upper() for j in I] for i in I])
    W=[(b/(2*r*r)).abs_upper() for b in ta]
    return v,X,W


def taylor(x,n):
    # P_i(x) = solution coefficient at t^i for epsilon=0.
    # (sigmoid g)'=sigmoid(g)(1-sigmoid(g))*g'.
    c=[x]
    rr=[];aa=[]
    gg=[];uu=[];ss=[];ds=[];p=[]
    for k in range(n):
        q=sum(dot(c[j],c[k-j]) for j in range(k+1))
        if k==0:
            rr.append(q.sqrt())
            assert rr[0]>0
        else:
            rr.append((q-sum(rr[j]*rr[k-j] for j in range(1,k)))/(2*rr[0]))
        h=[(c[k][i]-sum(rr[j]*aa[k-j][i] for j in range(1,k+1)))/rr[0] for i in I]
        aa.append(h)
        gg.append(vec(G,h));uu.append(vec(U,h))
        if k==0:
            ss.append(list(map(sigmoid,gg[0])))
            ds.append([v*(1-v) for v in ss[0]])
        else:
            ss.append([sum(j*gg[j][i]*ds[k-j][i] for j in range(1,k+1))/k for i in J])
            ds.append([(1-2*ss[0][i])*ss[k][i]-sum(ss[j][i]*ss[k-j][i] for j in range(1,k)) for i in J])
        p.append([sum(gg[j][i]*uu[k-j][i] for j in range(k+1)) for i in J])
        z=[sum(p[j][i]*ss[k-j][i] for j in range(k+1)) for i in J]
        c.append([v/(k+1) for v in vec(M,z)])
    return c


def tube(X,h):
    # For every solution starting in X and every 0 <= w <= W, an a priori box B.
    span=arb(0).union(h)
    v=evaluate(X,WBOX)
    radii=[(h*(2*b.abs_upper()+arb('0.01'))).abs_upper() for b in v]
    for _ in range(10):
        B=[x+ball(r) for x,r in zip(X,radii)]
        v=evaluate(B,WBOX)
        if all(b.contains_interior(x+span*u) for b,x,u in zip(B,X,v)):
            return B
        radii=[max(r,(h*(2*u.abs_upper()+arb('0.01'))).abs_upper()) for r,u in zip(radii,v)]
    raise ArithmeticError('reduce step for tube')


def advance(X,h):
    B=tube(X,h)
    f,L,b=evaluate(B,WBOX,True)
    assert max(sum(L[i,j] for j in I).abs_upper() for i in I)*h<1
    # Mean value bound for the difference between any covered solution and
    # the central solution started at mid(X) with w=0. The comparison matrix
    # has a nonnegative inverse by the convergent Neumann series.
    A=arb_mat([[arb(int(i==j))-h*L[i,j] for j in I] for i in I])
    rho=A.solve(col([X[i].rad()+h*W*b[i] for i in I])).entries()
    assert all(v.is_finite() for v in rho)
    # Taylor theorem: P_ORDER evaluated over the tube contains all remainders.
    p=taylor([v.mid() for v in X],ORDER-1)
    y=taylor(B,ORDER)[-1]
    for row in reversed(p):y=[v+h*r for v,r in zip(row,y)]
    result=[z+ball(r) for z,r in zip(y,rho)]
    assert all(z.is_finite() for z in result)
    return B,f,result


def event(z,name,velocity=None):
    r=norm(z)
    assert r>0
    if name=='quarter':
        return r-arb(1)/4 if velocity is None else dot(z,velocity)/r
    if velocity is None:return dot(X0,z)/r-arb(1)/arb(2).sqrt()
    return (dot(X0,velocity)-dot(X0,z)*dot(z,velocity)/(r*r))/r


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions are required')
    X0,G,U,M,W=constants()
    WBOX=arb(0).union(W)
    print("w_upper",W.str(10),flush=True)
    t=0;steps=0;X=X0
    brackets=[("quarter",2785070,2785090),("angle45",3587450,3587470)]
    recorded=set()
    # A succession of exact rational target times enforces the event brackets.
    targets=[(1800000,20000),(2500000,10000),(2785070,5000),
             (2785090,100),(3100000,4000),(3350000,2500),(3587450,1250),(3587470,100)]
    for target,dh in targets:
        while t<target:
            end=min(t+dh,target)
            h=arb(end-t)/1000000
            B,f,Y=advance(X,h)
            for name,lo,hi in brackets:
                if name in recorded:continue
                if end<=lo:
                    # No earlier contact: either whole tube is positive,
                    # or the function decreases with a still-positive endpoint.
                    assert event(B,name)>0 or (event(B,name,f)<0 and event(Y,name)>0),(name,t,end,event(Y,name))
                else:
                    assert t==lo and end==hi
                    assert event(X,name)>0 and event(Y,name)<0 and event(B,name,f)<0,(name,event(X,name),event(Y,name),event(B,name,f))
                    print(name,'bracket',lo,hi,'/ 1e6', 'values',event(X,name).str(10),event(Y,name).str(10),
                          'slope',event(B,name,f).str(10),flush=True)
                    recorded.add(name)
            X=Y;t=end;steps+=1
        print("at",t,"steps",steps,"max_radius",magnitude([v.rad() for v in X]).str(6),flush=True)
    assert recorded=={'angle45','quarter'}
    print('validated both first hits for every effective epsilon in [0,0.00064]')
