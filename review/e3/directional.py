"""Test lower-only and upper-only necessity and the H=2k+1 exception."""
from check import *

def upper_pair(h,k,i):
    a=i
    assert h>=2*k+2 and k>=3
    if i>=k and h-i-2>=k:
        def rep(x,y):
            return '0'*(i-k)+str(1-x)*k+str(x)+str(y)+str(1-y)*k+'0'*(h-i-2-k)
        return 'interior', [rep(0,0),rep(1,1)],[rep(0,1),rep(1,0)]
    rev=i!=k-1
    assert not rev or h-i-2==k-1
    def rep(s):
        u,x,y,v=s
        w=u*(k-1)+x+y+v+str(1-int(v))*k+'0'*(h-2*k-2)
        return w[::-1] if rev else w
    return 'boundary', [rep(s) for s in ['0100','1010','1101']],[rep(s) for s in ['0110','1001','1100']]


def audit(max_h=10):
    rows=[];exceptions=[]
    rng=np.random.default_rng(SEED+1)
    for h in range(2,max_h+1):
        keys=queries(h);X=patterns(h);A=features(X,keys)
        for k in range(2,h+1):
            t=target(X,k)
            for key in keys:
                if not retain(h,k,key) or key[1]==key[2]:continue
                kind,g,r=witnesses(h,k,key)
                full=[]
                for paths in [g,r]:
                    p=A[:,[int(s,2) for s in paths]].mean(1)
                    full.append(lp(A,p,t))
                lower=abs(full[1][0]-full[0][0]);assert lower>=1/3-1.e-9
                central=(key[2]==key[1]+1 and k>=3)
                upper_kind=kind;upper_gap=abs(full[1][1]-full[0][1]);upper1=g;upper2=r
                if central:
                    if h==2*k+1:
                        upper_kind='exception';assert upper_gap<1.e-9
                    else:
                        upper_kind,upper1,upper2=upper_pair(h,k,key[1])
                        ps=[A[:,[int(s,2) for s in paths]].mean(1) for paths in (upper1,upper2)]
                        assert np.flatnonzero(abs(ps[0]-ps[1])>1.e-9).tolist()==[keys.index(key)]
                        full=[lp(A,p,t) for p in ps]
                        upper_gap=abs(full[1][1]-full[0][1])
                if upper_kind!='exception':
                    assert upper_gap>=1/3-1.e-9,(h,k,key,upper1,upper2,full)
                rows.append(dict(H=h,k=k,b=key[0],left=key[1],right=key[2],lower_gap=lower,
                                  upper_kind=upper_kind,upper_gap=upper_gap,upper_law1='|'.join(upper1),upper_law2='|'.join(upper2)))
            if h!=2*k+1 or k<3:continue
            keep=np.array([retain(h,k,q) and not (q[2]==q[1]+1 and q[1] in (k-1,k)) for q in keys])
            for i in range(35):
                if i%2==0:w=rng.dirichlet(np.ones(len(t)))
                else:
                    w=np.bincount(rng.integers(len(t),size=10),minlength=len(t)).astype(float)
                    w/=w.sum()
                p=A@w;d=dict(zip(keys,p))
                M=sum(d[1,j,j+k-1]-(d[1,j-1,j+k-1] if j else 0) for j in range(h+1-k))
                a=d[1,k+1,h-1]-d[1,k,h-1]
                b=d[1,0,k-1]-d[1,0,k]
                c=1-d[1,k,k]-d[0,k-1,k+1]
                analytic=M-max(0,a+b-c)
                full=lp(A,p,t)
                drop=lp(A[keep],p[keep],t)
                gap=max(abs(full[1]-analytic),abs(full[1]-drop[1]))
                assert gap<1.e-8
                exceptions.append(dict(H=h,k=k,draw=i,full=full[1],no_pairs=drop[1],analytic=analytic,gap=gap))
        print(h,len(rows),'coordinate checks',len(exceptions),'exception laws',flush=True)
    for name,obj in [('directional_results',rows),('exception_results',exceptions)]:
        with (DST/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=obj[0]);w.writeheader();w.writerows(obj)
    print('min lower',min(x['lower_gap'] for x in rows),'min nonexception upper',min(x['upper_gap'] for x in rows if x['upper_kind']!='exception'),
            'max exception gap',max(x['gap'] for x in exceptions))
if __name__=='__main__':audit()
