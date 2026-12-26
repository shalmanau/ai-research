"""Diagnostic after the primary experiment. Uses norms, no orientation or training.

Manual table 4, 1-based columns within the list of sensors. Right calf,
right thigh, left thigh and left calf occupy positions 6, 7, 8 and 9.
No correction of official labels or reported scores is made.
"""
from windows import *
legs=[1,2,3,14,26,27,29,32,33]
def compare(a,sel):
    block=a[sel,1:-1].reshape(-1,9,2,3)[:,5:9]
    if len(block)<100:return {}
    out={}
    for m,name in [(0,'acc'),(1,'gyro')]:
        u=np.linalg.norm(block[:,:,m,:].astype('d'),axis=2)
        r=np.corrcoef(u.T)
        same=(r[0,1]+r[3,2])*.5;cross=(r[0,2]+r[3,1])*.5
        out.update({name+'_same':same,name+'_cross':cross,name+'_diff':same-cross})
    return out
def one(i,condition):
    a=open_rows(i,condition)
    idx=np.arange(len(a))
    y=a[:,-1]
    out=[]
    for activity in [0,-1,*legs]:
        sel=(np.isin(y,legs) if activity==-1 else (y>0 if not activity else y==activity))
        # Deliberately use the unseen time intervals, not a single row from the calibration split.
        keep=(idx%1000>=500)&(idx%1000<900)
        vals=compare(a,sel&keep)
        if not vals:continue
        row=dict(subject=i,condition=condition,activity=activity,n=int((sel&keep).sum()),**vals)
        out.append(row)
        if activity==-1:print(i,condition,'legs',(row['acc_diff'],row['gyro_diff']),flush=True)
    return out
if __name__=='__main__':
    rows=[]
    for i in [*GROUPS[0],*GROUPS[1]]+(list(GROUPS[2]) if 'all' in sys.argv else []):
        for sp in ('ideal','self'):rows+=one(i,sp)
    table('field_anatomy',rows)
