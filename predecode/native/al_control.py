"""Unplanned architecture controls after AL. No claim of exchangeable checkpoints."""
import csv,math,itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
def read(p):return list(csv.DictReader(Path(p).open()))
def save(p,rows):
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def cor(a,b):
    if np.ptp(a)<1.e-12 or np.ptp(b)<1.e-12:return math.nan
    return np.corrcoef(a,b)[0,1]
def resid(t,X):return t-X@np.linalg.lstsq(X,t,rcond=1e-12)[0]
def leave_out(y,X):
    p=np.zeros(len(y))
    for j in range(len(y)):
        q=np.arange(len(y))!=j
        p[j]=X[j]@np.linalg.lstsq(X[q],y[q],rcond=1e-12)[0]
    return np.abs(y-p).mean(),np.sqrt(np.mean((y-p)**2)),cor(p,y)
def conditional(s,y,grp):
    indices=[np.where(grp==j)[0] for j in np.unique(grp)]
    A=np.zeros_like(s);b=np.zeros_like(y)
    for I in indices:A[I]=s[I]-s[I].mean();b[I]=y[I]-y[I].mean()
    total=math.prod(math.factorial(len(q)) for q in indices)
    R=cor(A,b)
    if total>1000000:return R,total,math.nan
    corr=0;limit=abs(A@b)-1.e-9
    for part in itertools.product(*(itertools.permutations(I) for I in indices)):
        if abs(sum(A[i]@b[list(j)] for i,j in zip(indices,part)))>=limit:corr+=1
    return R,total,corr/total
def run():
    rows=read('results/al-by-model.csv')
    meta=read('results/first-forecast.csv')
    cases=[];controls=[];strata=[]
    for group in ('main','other','all_muon','all_with_lee'):
        use=[r for r in rows if r['delta']=='1' and (r['group']==group or group=='all_muon' and r['model']!='lee' or group=='all_with_lee')]
        get=lambda k:np.array([float(r[k]) for r in use])
        c=get('coda');depth=get('depth');s=get('s')
        x=np.ones((len(s),1))
        spec=dict(constant=x,coda=np.c_[x,c],no_coda=np.c_[x,c==0],angle=np.c_[x,s],
            arch=np.c_[x,c,depth],both=np.c_[x,c,s],all=np.c_[x,c,depth,s])
        for method in ('F','nll_drop','gain'):
            y=get(method)
            for key,design in spec.items():
                mae,rmse,corr=leave_out(y,design)
                controls.append(dict(group=group,metric=method,design=key,n=len(s),mae=mae,rmse=rmse,loo_cor=corr))
            for key,var in [('S',s),('no_coda',(c==0).astype(float)),('neg_coda',-c),('depth',depth)]:
                if np.ptp(var)==0:continue
                Y=rankdata(y);U=rankdata(var)
                if group=='main' and key=='S':
                    for ctrl,g in [('coda',c),('depth',depth)]:
                        rc,n,p=conditional(U,Y,g)
                        strata.append(dict(group=group,outcome=method,blocks=ctrl,partial_rank_corr=rc,permutations=n,p_two_sided=p))
                for ctrl,X in [('none',x),('coda',np.c_[x,rankdata(c)]),('arch',np.c_[x,rankdata(c),rankdata(depth)])]:
                    a=resid(U,X);b=resid(Y,X)
                    cases.append(dict(group=group,metric=method,x=key,conditioned=ctrl,n=len(y),rho=cor(a,b),signs=int(((s>=30)==(y>0)).sum())))
    save('results/al-controls.csv',cases);save('results/al-loo.csv',controls);save('results/al-conditional.csv',strata)
    for r in strata:print(r)
    for r in cases:
        if r['x']=='S' and r['conditioned']=='none':print(r['group'],r['metric'],round(r['rho'],3),r['signs'],'/',r['n'])
if __name__=='__main__':run()
