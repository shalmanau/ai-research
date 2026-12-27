"""Independent exact-integer and split validation. Uses no models."""
from ctypes import c_int as I,c_void_p as P
from pathlib import Path
import numpy as np
from intsafe import shift
from intsafe.accelerator import Packed,compiled,data
def audit(so=None):
    lib=compiled(so)
    lib.shift_prepare.argtypes=[P,I,I,P,P,P]
    lib.shift_prepare.restype=I
    rng=np.random.default_rng(5918462)
    byte_rows=0;cells=0
    def check(a):
        nonlocal byte_rows
        m,k=a.shape;u=np.empty_like(a)
        r=np.empty(a.shape,np.int32);choices=np.empty((m,3),np.int32)
        status=lib.shift_prepare(data(a),m,k,data(u),data(r),data(choices));assert not status,status
        d,fix,f,c=shift.split(a)
        assert np.array_equal(u,d)
        assert np.array_equal(r,fix)
        assert np.array_equal(choices[:,0],f)
        assert np.array_equal(choices[:,1],c)
        assert np.array_equal(choices[:,2],(r!=0).sum(1))
        byte_rows+=len(a)
    for start in range(0,65536,512):
        nums=np.arange(start,start+512)
        pairs=np.stack([nums//256,nums%256],-1).astype('u1')
        check(pairs)
        check(np.concatenate([pairs,255-pairs],axis=1))
        check(np.tile(pairs,(1,16)))
    widths=[4,8,12,16,24,28,32,36,64,100,124,128,256,512,768,1024,3072,4096,16384]
    for k in widths:
        for i in range(2):
            m=int(rng.integers(61,131)) if k<=1000 else 31
            n=int(rng.integers(1,270)) if k<=1000 else 17
            b=int(rng.choice([16,32,64,128,256]))
            a=rng.integers(0,256,(m,k),dtype='u1')
            a[0]=255;a[1]=0;a[2]=128;a[3]=0;a[3,:2*(k//4)]=255
            a[4::3]%=128;a[5::3]=255-a[5::3]%128
            check(a)
            az=int(rng.integers(0,256)) if i else int(rng.choice([0,255]))
            w=rng.integers(-128,128,(k,n),dtype='i1')
            w[:,0]=-128;w[:,-1]=127
            gt=((a.astype(np.float64)-az)@w.astype(np.float64)).astype(np.int32)
            for mode in ('shift','split'):
                p=Packed(w,mode,b,lib)
                for mr in range(1,6):
                    r=p(a,az,mr)
                    assert np.array_equal(r,gt),(k,n,b,m,mr,mode,np.argwhere(r!=gt)[:5])
                    cells+=r.size
    print('uint8 rows vs vectorized optimum',byte_rows,'integer cells vs exact',cells,flush=True)
if __name__=='__main__':
    import sys
    audit(*sys.argv[1:])
