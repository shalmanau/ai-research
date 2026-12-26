"""Generate a self-contained research demo. All empirical values are computed from stored arrays."""
from pathlib import Path
import numpy as np
import json,csv,hashlib
HERE=Path(__file__).resolve().parent
LAB=HERE.parent
def build():
    folder=LAB/'reports/native'
    z=np.load(folder/'timer/scales.npz')
    eq=json.loads((folder/'reduced/timer.json').read_text())
    assert eq['width']==[4,4] and eq['D']==1536
    pre=np.median(z['pre'],1).astype('d')
    lookup=[]
    for j,factor in enumerate(z['scale']):
        # Positions correspond to the outputs of steps 3..16, with the instantaneous
        # intervention reflected at index 5. Turn times are from the sixteenth-step study.
        R=z['length'][:,j].astype('d')
        L=np.r_[pre[3:5],np.median(R,axis=1)]
        turns=6+np.argmin(z['cos'][:,j],0)
        low,high=np.quantile(R,[.10,.90],axis=1)
        roundq=lambda x:list(map(float,np.round(x,4)))
        lookup.append(dict(multiplier=float(factor),radius=roundq(L),
              lower=roundq(np.r_[np.quantile(z['pre'][3:5],.1,axis=1),low]),
              upper=roundq(np.r_[np.quantile(z['pre'][3:5],.9,axis=1),high]),turn=float(np.median(turns)),
              hist=np.bincount(turns,minlength=17)[6:].tolist()))
    data=dict(equations=eq,runs=lookup,cells=[3051,1283,1436,3377,4459,3523,497,4660])
    f=HERE/'clock.src'
    content=f.read_text()
    assert content.count('/*CLOCK_DATA*/')==1
    data=json.dumps(data,separators=(',',':'),allow_nan=False)
    (HERE/'clock.html').write_text(content.replace('/*CLOCK_DATA*/',data))
    print('model',hashlib.sha256(data.encode()).hexdigest(),'bytes',len(data))
if __name__=='__main__':build()
