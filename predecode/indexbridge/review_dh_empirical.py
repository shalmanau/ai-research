"""Model-free DH audit, using rational arithmetic on stored floating aggregates.

Optional LP search, followed by verification in the same code. A second mode
replays saved coefficients without running a solver or reading model files.
The three proposed atoms have individual columns, as does each outside event.
The computed TV certificate is the minimum expectation gap over all rows.
"""
from pathlib import Path
from statistics import median,mean
import sys,json,hashlib,base64,gzip,zlib,math,warnings
from review_dh import Q,sparse_direction,sparse_upper,dot
from itertools import product


EVENTS=('serial','greedy','hull','hullplus')
SOURCE=Path('../data/dhlocal/dh-medium.json.gz')
CR=Path('review_dh_coefficients.json')


def close(x,y,tol=1.e-10):
    assert abs(float(x)-float(y))<=tol,(x,y)


def mat(pr):
    return [list(map(Q,x)) for x in pr]


def transpose(A):
    return list(zip(*A))


def columns(row,arm):
    n=row['vocab']
    idx=row['offered']
    v=(1<<n)-1
    offered=sum(1<<int(i) for i in idx)
    outside=v^offered
    q=list(map(Q,row['q']))
    q=[x/sum(q) for x in q]
    K=mat(arm['K']);p=list(map(Q,arm['p']))
    T=K+[p];m=len(q)
    assert m==3 and len(idx)==len(set(idx))==m
    assert min(q)>0 and all(min(z)>=0 and sum(z)<=1 for z in T)
    topacc=[min(q[i],z[i]) for i,z in enumerate(K)]
    rates=[]
    for i,z in enumerate(K):
        excess=1-sum(map(min,q,z))
        rates.append((q[i]-topacc[i])/excess if excess else Q(0))
    assert min(rates)>=0 and max(rates)<=1
    close(arm['acceptance'],sum(topacc))
    close(arm['nominal'],sum(map(min,q,p)))
    Rout=[topacc[j]+sum(rates[i]*max(0,K[i][j]-q[j]) for i in range(m)) for j in range(m)]
    # From here K' includes p as the last member, separately identified.
    columns=[z+[1-sum(z)] for z in T]
    Rout.append(sum(w*z[m] for w,z in zip(rates,columns)))
    assert sum(Rout)==1
    groups=[outside]
    for name in ('outside',*EVENTS):
        mask=arm['masks'][name]
        buf=zlib.decompress(base64.b64decode(mask['bits'],validate=True))
        assert hashlib.sha256(buf).hexdigest()==mask['digest']
        assert len(buf)==(n+7)//8
        s=int.from_bytes(buf,'little')
        assert s&~v==0 and s.bit_count()==mask['size']
        e=[(s>>i)&1 for i in idx]
        assert e==mask['inside']
        G=s&outside
        if name=='outside':assert G==outside and sum(e)==0
        actual=[Q(t)-dot(z,e) for z,t in zip(T,mask['K']+[mask['p']])]
        assert all(-1e-12<=t<=r[m]+1e-12 for t,r in zip(actual,columns))
        if not G:
            for t in actual:close(t,0)
            actual=[Q(0)]*len(T)
        if G==outside:
            for t,r in zip(actual,columns):close(t,r[m])
            actual=[r[m] for r in columns]
        if name!='outside':
            for t,r in zip(actual,columns):r.append(t)
            groups.append(G)
            Rout.append(dot(rates,actual[:-1]))
        Rs=dot(Rout[:m],e)+dot(rates,actual[:-1])
        close(Rs,mask['R'])
        if name=='serial':close(Rs-Q(mask['p']),arm['tv'])
        if name=='greedy':close(Rs-Q(mask['K'][0]),arm['vs_greedy'])
        if name in ('hull','hullplus'):
            prob=mask['K']+([mask['p']] if name=='hullplus' else [])
            close(arm[name]['lower'],Rs-max(map(Q,prob)))
            assert arm[name]['upper']+1e-10>=arm[name]['lower']
    # Every possible value of a linear combination of these basis functions.
    L=len(Rout)
    cats=[tuple(int(i==j) for j in range(L)) for i in range(m)]
    for bits in product((0,1),repeat=len(EVENTS)):
        current=outside
        for sign,g in zip(bits,groups[1:]):current&=(g if sign else (outside^g))
        if current:cats.append((0,)*m+(1,)+bits)
    A=[[a-b for a,b in zip(Rout,z)] for z in columns]
    return q,p,rates,columns,Rout,A,cats


def lp(c,**kwargs):
    import numpy as np
    from scipy.optimize import linprog,OptimizeWarning
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning)
        result=linprog(c,**kwargs,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,
                                                        'dual_feasibility_tolerance':1e-9})
    if not result.success:raise RuntimeError(result.message)
    assert np.isfinite(result.x).all()
    return result.x


def choose_scores(A,cats):
    L=len(A[0])
    rows=[[-float(u) for u in row]+[1] for row in A]
    b=[0]*len(rows)
    for x in cats:
        rows.append(list(x)+[0]);b.append(1)
        rows.append([-p for p in x]+[0]);b.append(0)
    # A finite coefficient cap prevents ill-conditioned null directions.
    x=lp([0]*L+[-1],A_ub=rows,b_ub=b,bounds=[(-128,128)]*L+[(0,1)])
    return x[:-1].tolist()


def cert(A,cats,raw):
    f=list(map(Q,raw))
    vals=[dot(f,v) for v in cats]
    a,b=min(vals),max(vals)
    if a==b:return 0.
    # Each K, p, R is a probability vector. Its expectation of any constant
    # is the same. Centering costs zero and the range is exactly b-a.
    for row in A:assert sum(row[:4])==0
    return max(0.,min(dot(f,row)/(b-a) for row in A))


def resilient(A,cats,raw,tol=Q(1,10**10)):
    f=list(map(Q,raw))
    vals=[dot(f,v) for v in cats]
    D=max(vals)-min(vals)
    if not D:return 0.
    # Top3 atoms and original event masses have error <=tol, as does each
    # normalized proposal coordinate. See review_dh_data.md for the estimate.
    C=sum(map(abs,f))/D
    return max(0.,cert(A,cats,raw)-tol*(27+16*C))


def coarse(A):
    return [row[:4] for row in A], [tuple(int(i==j) for i in range(4)) for j in range(4)]


def event_basis(A):
    m=3;L=len(A[0]);best=Q(0)
    for f in product((0,1),repeat=m):
        options=[(0,)*(L-m),(1,)+(0,)*(L-m-1)]
        for t in range(m+1,L):
            g=tuple(int(i==t) for i in range(m,L))
            options.append(g)
            options.append((1,)+tuple(-i for i in g[1:]))
        for z in options:best=max(best,min(dot(f+z,u) for u in A))
    return best


def mixture_choice(A,B,rates):
    # Minimize a valid TV upper bound against a convex mixture. Individual
    # proposed atoms are scored separately. On the complement R = rates @ K.
    # Unknown per-token signs there are bounded by absolute row coefficients.
    m=3;l=len(A);cols=m+l
    c=[0]*l+[1]*m+[float(z[m]) for z in B]
    rows=[];rhs=[]
    for t in range(cols):
        if t<m:
            a=[float(row[t]) for row in A];b=0.
        else:
            a=[int(t-m==j) for j in range(l)]
            b=float(rates[t-m]) if t-m<len(rates) else 0.
        ab=[-int(k==t) for k in range(cols)]
        rows.extend([a+ab,[-v for v in a]+ab]);rhs.extend([b,-b])
    x=lp(c,A_ub=rows,b_ub=rhs,A_eq=[[1]*l+[0]*cols],b_eq=[1],bounds=(0,None))
    return x[:l].tolist()


def mixture_bound(A,B,rates,raw):
    w=[max(0,Q(v)) for v in raw]
    assert sum(w)>0
    w=[x/sum(w) for x in w]
    supplied=tuple(rates)+(0,)*(len(A)-len(rates))
    return (sum(abs(dot(w,v)) for v in transpose(A)[:3])+sum(abs(x-y)*z[3] for x,y,z in zip(w,supplied,B)))/2


def record(row,arm,name,existing=None):
    q,p,rates,B,Y,all_A,cats=columns(row,arm)
    aligned=name=='aligned'
    assert len(arm['hashes'])==3
    assert arm['step_equal']==sum(h==row['step']['hash'] for h in arm['hashes'])
    assert arm['drift']==(len(set(arm['hashes']))>1)
    if aligned and arm['step_equal']==3:
        for j in range(3):assert all_A[j]==all_A[-1]
    eps=list(map(Q,arm['epsilon']))
    assert all(0<=x<=1 for x in eps)
    s=arm['masks']['serial'];S=[bool(x) for x in s['inside']]
    u=Q(s['p'])-sum(x for x,b in zip(p,S) if b)
    extra=s['size']>sum(S)
    if not extra:close(u,0);u=Q(0)
    else:
        assert -1e-12<=u<=1-sum(p)+1e-12
        u=min(1-sum(p),max(Q(0),u))
    direct=sum(map(min,q,eps))
    close(arm['upper'],direct)
    sharp=sparse_upper(p,q,eps)
    conditional=sparse_direction(p,q,eps,S,u,extra)
    measured=arm['tv']
    assert measured<=conditional+1e-10 and conditional<=sharp+1e-10 and sharp<=direct+1e-10
    score=dict(tv=measured,rate_sum=float(sum(rates)),sum_bound=float(direct),sparse_bound=float(sharp),
               event_bound=float(conditional),nominal=arm['nominal'],acceptance=arm['acceptance'],
               loss=arm['nominal']-arm['acceptance'],amplified=measured>max(eps)+1e-9,
               step_equal=arm['step_equal'],special=row['special'])
    # A single active t=1 makes the full R equal to one of the K rows.
    unit=(sum(rates)==1 and max(rates)==1)
    if unit:assert all(w==0 for w in all_A[rates.index(1)])
    score['unit_donor']=int(unit)
    score['rate_abs_diff']=float(abs(sum(rates)-1))
    score['drift']=int(arm['drift'])
    assert arm['reference']<1e-11
    coeff={}
    import numpy as np
    for needle,k in [('hull',3),('hullplus',4)]:
        A=all_A[:k]
        original=max(0.,arm[needle]['lower'])
        shallow,simple=coarse(A)
        if existing is None:
            if aligned and arm['step_equal']==3:
                f=[0.]*len(A[0]);w=[1.]+[0.]*(k-1);g=[0.]*4
            else:
                f=choose_scores(A,cats)
                w=mixture_choice(A,B[:k],rates)
                g=choose_scores(shallow,simple)
        else:f,w,g=existing[needle]
        coeff[needle]=[f,w,g]
        assert len(f)==len(A[0]) and len(w)==k
        event=float(event_basis(A))
        compact=float(cert(shallow,simple,g))
        compact_robust=float(resilient(shallow,simple,g))
        full_robust=float(resilient(A,cats,f))
        lower=max(float(cert(A,cats,f)),event,compact)
        upper=float(mixture_bound(A,B[:k],rates,w))
        assert min(arm[needle]['mix'])>=0 and abs(sum(arm[needle]['mix'])-1)<1e-12
        best=min(upper,arm[needle]['upper'],arm['mixture'])
        if needle=='hullplus':best=min(best,arm['tv'],score['hull']['best_upper'])
        assert original<=event+1e-10 and lower<=best+1e-10,(original,event,lower,best)
        smallest=np.linalg.svd(np.asarray([x[3:] for x in B[:k]],dtype='d'),compute_uv=False)[-1]
        score[needle]=dict(original=original,event=event,dual=lower,upper=arm[needle]['upper'],
                           outside_upper=upper,best_upper=best,interval=max(0.,best-lower),
                           added_event=event-original,added_dual=lower-event,
                           coarse=compact,coarse_robust=compact_robust,dual_robust=full_robust,
                           smallest_singular=float(smallest))
    return score,coeff


def describe(rows):
    a=sorted(map(float,rows))
    return dict(n=len(a),minimum=a[0],median=median(a),maximum=a[-1],mean=mean(a),
                above_001=sum(x>.01+1e-10 for x in a),positive=sum(x>1e-9 for x in a))


def summarize(rows):
    out={k:describe(z[k] for z in rows) for k in rows[0] if k not in ('hull','hullplus','amplified','special','step_equal','drift','unit_donor')}
    for key in ('hull','hullplus'):
        out[key]={k:describe(r[key][k] for r in rows) for k in rows[0][key]}
        out[key]['unresolved_001']=sum(r[key]['dual_robust']<=.01+1e-10 and r[key]['best_upper']>.01+1e-10 for r in rows)
        out[key]['rate_prediction_mismatches']=sum((r['rate_abs_diff']>1e-8)!=(r[key]['dual_robust']>1e-9) for r in rows)
    for key in ('amplified','special','step_equal','drift','unit_donor'):
        out[key]=sum(x[key] for x in rows)
    out['n']=len(rows)
    out['rate_differs_from_one']=sum(abs(z['rate_sum']-1)>1e-8 for z in rows)
    out['sparse_better']=sum(z['sparse_bound']<z['sum_bound']-1e-8 for z in rows)
    out['conditional_better']=sum(z['event_bound']<z['sparse_bound']-1e-8 for z in rows)
    for key in ('sum_bound','sparse_bound','event_bound'):
        if min(z[key] for z in rows)>1e-10:
            out[key+'_tightness']=describe(z['tv']/z[key] for z in rows)
    return out


def run():
    data=json.loads(gzip.decompress(SOURCE.read_bytes()))
    assert data['complete'] and len(data['runs'])==data['count']==96 and data['start']==352
    assert data['tag']=='medium' and data['precise'] and data['threads']==1
    cat=json.loads(Path('../intsafe/decoder_files.json').read_text())
    assert data['model']==cat['medium'] and data['proposal']==cat['smol']
    assert cat['medium']['files']['tokenizer.json'][1:]==cat['smol']['files']['tokenizer.json'][1:]
    assert len(set(q['document'] for q in data['runs']))==len(data['runs'])
    if '--full' in sys.argv:
        from review_ghost import docs,select
        ordered=docs()
        spec,ban,shape=select('smol',ordered,448)
        second,_,_=select('medium',ordered,448)
        assert spec==second
        assert not {x[2] for x in spec[:352]}&{x[2] for x in spec[352:]}
        for j,x in enumerate(data['runs']):
            assert (x['document'],x['ids_digest'])==tuple(spec[j+352][:2])
    old=json.loads(CR.read_text()) if '--check' in sys.argv else None
    traces={k:[] for k in ('base','aligned')}
    certificates=[]
    for n,r in enumerate(data['runs']):
        if n%12==0:print('row',n,flush=True)
        assert len(r['offered'])==len(set(r['offered']))==3
        assert sorted(r['draft_logits'],reverse=True)==r['draft_logits']
        assert not r['draft']['gap'] or r['draft']['token']==r['offered'][0]
        raw=[math.exp(x-max(r['draft_logits'])) for x in r['draft_logits']]
        close(sum(r['q']),1)
        for x,y in zip(raw,r['q']):close(x/sum(raw),y)
        assert r['arms']['base']['p']==r['arms']['aligned']['p']
        pair={}
        for name in traces:
            arm=r['arms'][name]
            if n<2:assert arm['repeated']
            z,replay=record(r,arm,name,old[n][name] if old else None)
            traces[name].append(z);pair[name]=replay
        certificates.append(pair)
    if old is not None:assert certificates==old
    else:CR.write_text(json.dumps(certificates,separators=(',',':'),allow_nan=False)+'\n')
    out={key:summarize(z) for key,z in traces.items()}
    for key,x in out.items():
        print(key,x['tv'],x['step_equal'])
        for group in ('hull','hullplus'):
            print(group,[(k,x[group][k]['above_001'],round(x[group][k]['median'],6)) for k in ('original','event','dual','best_upper','interval')])
    dest=Path('review_dh_empirical.json')
    if old is not None:assert json.loads(dest.read_text())==out
    else:dest.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    run()
