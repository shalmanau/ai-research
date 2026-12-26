"""REALDISP. All calibration windows are chosen by row number, including unlabelled rows."""
from extract import *
from dataclasses import dataclass
from typing import NamedTuple
GROUPS=((1,2,3,7,10),(4,5,8,9,11),(12,14,15,16,17))
IDS=np.arange(9)
NAMES=('RLA','RUA','BACK','LUA','LLA','RC','RT','LT','LC')
assert set(sum(GROUPS,()))==set(range(1,18))-{6,13}
def source_ids(fold):
    return [i for i in range(1,18) if i not in GROUPS[fold]]
def windows(subject,condition,step=50,seconds=2):
    a=open_rows(subject,condition)
    L=50*seconds
    start=np.arange(0,len(a)-L+1,step)
    if condition!='ideal':
        start=start[(start%1000>=500)&(start%1000+L<=900)]
    ix=start[:,None]+np.arange(L)
    t=a[ix,0];y=a[ix,-1]
    sel=(y[:,0]>0)&(y==y[:,[0]]).all(1)&(abs(np.diff(t,axis=1)-.02)<.005).all(1)
    if condition!='ideal':
        assert np.all((ix[sel]%1000>=500)&(ix[sel]%1000<900))
    x=a[ix[sel],1:-1].reshape(-1,L,9,2,3).copy()
    return x,y[sel,0].astype('i')-1,start[sel]
def calibrate(subject,condition='self',mode='split'):
    a=open_rows(subject,condition)
    # No condition on the activity column.
    ids=np.arange(len(a))
    if mode=='split' and condition!='ideal':ids=ids[ids%1000<400]
    elif mode=='comparable':ids=ids[ids%1000<400]
    elif mode=='prefix':ids=ids[ids<120*50]
    elif mode in ('all','split'):pass
    else:raise KeyError(mode)
    valid=np.diff(ids)==1
    valid&=abs(np.diff(a[ids,0])-.02)<.005
    return a[ids,1:-1].reshape(-1,9,2,3).copy(),valid
def table(tag,rows):
    with open('results/'+tag+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def count():
    stats=[]
    for condition,subjects in [('ideal',range(1,18)),('self',sum(GROUPS,()))]:
        for i in subjects:
            x,y,t=windows(i,condition)
            v,b=calibrate(i,condition)
            rec=dict(id=i,kind=condition,windows=len(y),classes=len(set(y)),for_stats=len(v),distinct=len(np.unique((t[:,None]+np.arange(100)).ravel())))
            stats.append(rec);print(rec,flush=True)
    table('field_windows',stats)
if __name__=='__main__':count()
