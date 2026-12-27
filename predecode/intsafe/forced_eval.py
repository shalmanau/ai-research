"""DH-DI. Analytic lower bounds independent of what is done after a rejection.
Solve the 3-token acceptance LP over the rationals, using saved binary64 masses.
Both a primal mixture and a dual soft event must achieve the same value.
"""
import base64,gzip,json,sys,statistics as S,math,hashlib
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations as choose,product
from intsafe.consistency_eval import dump,interval
def solve(A,b):
    # Small exact square system. Return None only on a singular basis.
    B=[list(map(F,row))+[F(x)] for row,x in zip(A,b)]
    for j in range(len(B)):
        k=next((k for k in range(j,len(B)) if B[k][j]),None)
        if k is None:return
        B[j],B[k]=B[k],B[j]
        z=B[j][j];B[j]=[x/z for x in B[j]]
        for k,r in enumerate(B):
            if k!=j and r[j]:B[k]=[x-r[j]*y for x,y in zip(r,B[j])]
    return [r[-1] for r in B]
def dot(v,w):return sum(a*b for a,b in zip(v,w))
def positive(v):return sum((a for a in v if a>0),F(0))
def separation(m,rows):
    # All rows are restricted to the support of m.
    a=range(len(m));k=range(len(rows));n=len(m)
    P=[[F(x)-F(y) for x,y in zip(m,r)] for r in rows] # P_ji = m_i - K_ji
    Pcol=list(zip(*P))
    target=None;best=-1
    for s in range(1,min(n+1,len(rows))+1):
        for use in choose(k,s):
            # A primal vertex in the simplex is found by fixing s-1 active coordinates.
            for eq in choose(a,s-1):
                mat=[[1]*s]+[[P[j][i] for j in use] for i in eq]
                f=solve(mat,[1]+[0]*(s-1))
                if not f or min(f)<0:continue
                theta=[F(0)]*len(rows)
                for j,u in zip(use,f):theta[j]=u
                cost=positive(dot(c,theta) for c in Pcol)
                if target is None or cost<target:target=cost;mix=theta
    # Maximize the gap over soft events in the unit cube. Stop with an exact witness.
    for s in range(1,min(n+1,len(rows))+1):
        for use in choose(k,s):
            U=[[P[j][i]-P[use[0]][i] for i in a] for j in use[1:]]
            for free in choose(a,s-1):
                rest=[i for i in a if i not in free]
                for bits in product(range(2),repeat=len(rest)):
                    w=[F(0)]*n
                    for i,b in zip(rest,bits):w[i]=F(b)
                    f=solve([[row[i] for i in free] for row in U],[-dot(row,w) for row in U])
                    if f is None or any(x<0 or x>1 for x in f):continue
                    for j,u in zip(free,f):w[j]=u
                    gap=min(dot(row,w) for row in P)
                    assert gap<=target
                    if gap==target:
                        assert sum(mix)==1 and min(mix)>=0
                        return target,mix,w
                    best=max(best,gap)
    raise RuntimeError((target,best))
def vec(t):return '|'.join(str(x) for x in t)
def finite(path):
    d=json.load(gzip.open(path));assert d['complete'] and d['count']==len(d['runs'])==96
    docs=[];stats=[]
    for r in d['runs']:
        q=list(map(F,r['q']))
        for arm,b in r['arms'].items():
            K=[list(map(F,k)) for k in b['K']];p=list(map(F,b['p']))
            m=[min(u,w[i]) for i,(u,w) in enumerate(zip(q,K))]
            assert abs(float(sum(m))-b['acceptance'])<1e-12
            lower=positive(u-v for u,v in zip(m,p))
            assert 0<=float(lower)<=b['tv']+1e-10
            info=dict(document=r['document'],arm=arm,accepted=float(sum(m)),forced=float(lower),actual=b['tv'],
                overhead=b['tv']-float(lower),subset=float(sum(p)),max_k=float(max(map(sum,K))),
                forced_support=max(0.,float(sum(m)-max(map(sum,K+[p])))),
                one=float(max([F(0)]+[u-v for u,v in zip(m,p)])))
            for name,Z in (('hull',K),('plus',K+[p])):
                optimum,mixture,soft=separation(m,Z)
                info[name]=float(optimum)
                info[name+'_mix']=vec(mixture);info[name+'_event']=vec(soft)
                info[name+'_exact']=str(optimum)
            assert info['plus']<=min(info['forced'],info['hull'])+1e-13
            assert info['plus']+1e-13>=info['forced_support']
            docs.append(info)
    for arm in ['base','aligned']:
        w=[z for z in docs if z['arm']==arm]
        stats.append(summary(w,arm))
        for name in ['forced','hull','plus','forced_support']:
            r=max(w,key=lambda y:y[name])
            print(arm,name,'above',sum(z[name]>.01 for z in w),'max',r[name],'doc',r['document'])
    return docs,stats
def summary(w,arm):
    n=len(w)
    info=dict(arm=arm,n=n)
    for k in 'forced actual one hull plus overhead forced_support covered higher upper clean'.split():
        if k not in w[0]:continue
        v=[u[k] for u in w];cnt=sum(x>.01 for x in v)
        for t,b in [('mean',S.mean(v)),('median',S.median(v)),('max',max(v)),('max_doc',w[v.index(max(v))]['document']),
                    ('over_1',cnt),('ci',interval(cnt,n)),('over_5',sum(x>.05 for x in v)),
                    ('nonzero',sum(x>1e-9 for x in v))]:
            info[k+'_'+t]=b
    return info
def full(path):
    d=json.load(gzip.open(path));assert d['complete'] and len(d['runs'])==d['count']==192 and d['start']==448
    assert len(set(q['document'] for q in d['runs']))==192 and d['precise']
    assert d['tag']=='medium' and d['proposal']['files']['tokenizer.json'][1:]==d['model']['files']['tokenizer.json'][1:]
    docs=[];stats=[]
    for r in d['runs']:
        assert len(set(r['offered']))==len(r['fixed'])==len(r['hashes'])==8
        assert r['equal']==sum(x==r['step']['hash'] for x in r['fixed'])
        assert [q['T'] for q in r['stats']]==[1.,.8,.5]
        for j,q in enumerate(r['stats']):
            assert q['q']==sorted(q['q'],reverse=True) and abs(sum(q['q'])-q['covered'])<1e-12
            m=list(map(min,q['q'],q['diagonal']));assert m==q['accepted']
            vals=[max(x-y,0) for x,y in zip(m,q['p'])]
            assert abs(sum(vals)-q['lower'])<1e-12
            assert q['higher']+1e-12>=q['lower']>=0 and q['higher']<=q['covered']+1e-12
            assert abs(q['dual']-q['under_p']-q['higher'])<1e-12
            assert abs(q['upper']-min(1.,q['higher']+1.-q['covered']))<1e-12
            assert all(x<=y+1e-13 for x,y in zip(m,q['partial_raw']))
            if r['equal']==8:assert r['clean'][j]==0
            docs.append(dict(document=r['document'],T=q['T'],forced=q['lower'],one=max(vals),single_id=r['offered'][vals.index(max(vals))],
                covered=q['covered'],higher=q['higher'],upper=q['upper'],clean=r['clean'][j],matched=r['equal'],
                special=int(r['special']),any_special=int(r['any_special']),independent=len(set(r['hashes']))))
    for T in (1.,.8,.5):
        seq=[u for u in docs if u['T']==T]
        for tag,w in [('all',seq),('ordinary',[u for u in seq if not u['special'] and not u['any_special']])]:
            if not w:continue
            info=summary(w,tag)
            info.update(T=T,exact=sum(z['matched'] for z in w),calls=8*len(w))
            stats.append(info)
            print(T,tag,'n',len(w),'L>1%',info['forced_over_1'],info['forced_ci'],'max',info['forced_max'],'doc',info['forced_max_doc'],
                  'single',info['one_over_1'],'partial forced',info['higher_over_1'],'exact',info['exact'],'/',info['calls'])
    assert d['full']['document']==stats[0]['forced_max_doc']
    for kind in ('three','full'):
        if kind in d:
            f=d[kind]
            assert hashlib.sha256((path.parent/f['file']).read_bytes()).hexdigest()==f['sha']
    return docs,stats
def main(files):
    out=Path('results');out.mkdir(exist_ok=True)
    for file in files:
        p=Path(file);name=p.name[:2]
        assert name in ('dh','di')
        docs,stats=(finite if name=='dh' else full)(p)
        dump(out/(name+'-forced-documents.csv'),docs)
        dump(out/(name+'-forced-summary.csv'),stats)
if __name__=='__main__':main(sys.argv[1:] or sorted(Path('data').glob('d[hi]*/d[hi]-*.json.gz')))
