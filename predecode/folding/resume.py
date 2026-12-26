"""Small diagnostic recovery of the calibration group solve on CPU, no test examples."""
import os,sys
from pathlib import Path
from fuse import *
def main():
    t.set_num_threads(1);reader.dtype=t.float32
    tag='raw'
    m=reader.Decoder(tag,'cpu')
    skip=mask(m.L)
    assert len(skip)==10
    q=[('valid',8)]
    n=8
    trial('reports/fold/recovery-point',tag,48,n,q,skip,
          [Spec('native'),Spec('delete'),Spec('rms','student',.05,0),Spec('rms','student',.05,128)],
          m=m,bs=4)
    cfg=[Recipe('up','chain',.05,a) for a in (0,128)]
    cfg+=[Recipe('joint','chain',.05,a,False,.25) for a in (0,128)]
    lab('reports/fold/recovery-static',tag,48,n,q,skip,cfg,m=m,bs=4,verify=True)
if __name__=='__main__':main()
