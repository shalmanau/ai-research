from intsafe.accelerator import *
from intsafe.test_packing import known,product_check,saturate
import sys
def verify(lib):
    rng=np.random.default_rng(1281337)
    count=bad=reflected=saved=0
    for i in range(270):
        n=int(rng.integers(1,151));k=int(rng.integers(1,19));m=int(rng.integers(1,17))
        if i%3==0:k=(k+3)&~3
        w=rng.integers(-128,128,(k,n),dtype='i1')
        a=rng.integers(0,256,(m,k),dtype='u1')
        if i<2:w.fill(-128 if i==0 else 127)
        if i%4==0:a[0]=255
        z=int(rng.integers(256))
        block=int(rng.choice([16,32,64,128,256]))
        target=product_check(a,w,z)
        if k%4==0:
            baseline=Packed(w,'direct',block,lib)
            other=saturate(a,w,z)
            bad+=int(np.sum(other!=target))
            for m0 in range(1,6):assert np.array_equal(baseline(a,z,mr=m0),other)
        x=Packed(w,'safe',block,lib);y=Packed(w,'reflect',block,lib)
        for m0 in range(1,6):
            assert np.array_equal(x(a,z,mr=m0),target)
            assert np.array_equal(y(a,z,mr=m0),target)
            count+=target.size*2
        for info,naive in zip(y.tiles,x.tiles):
            assert info['extra']<=naive['extra']
            reflected+=info['flips']
            saved+=naive['extra']-info['extra']
        if k<=13:
            j=0
            for desc in y.tiles:
                c=w[:,j:j+desc['n']].astype(int)
                j+=desc['n']
                same=np.max(abs(c[:,None,:]+c[None,:,:]),axis=2)<=128
                opp=np.max(abs(c[:,None,:]-c[None,:,:]),axis=2)<=128
                allow=~(c==-128).any(1)
                no=~(same|(opp&(allow[:,None]|allow[None,:])))
                np.fill_diagonal(no,True)
                assert known(no)==desc['extra']
    print('random shapes',270,'output cells incl. different unrolls',count,'differences 0, reference saturation failures',bad,
          'flips',reflected,'padding avoided',saved,flush=True)
    for k,n,b in ((768,768,128),(768,3072,256),(3072,768,128),(257,134,48),(141,1,16)):
        w=np.clip(np.round(rng.normal(size=(k,n))*24),-128,127).astype(np.int8)
        a=rng.integers(0,256,(63,k),dtype='u1')
        z=127
        target=((a.astype(float)-z)@w.astype(float)).astype(np.int32)
        for mode in ('safe','reflect'):
            c=Packed(w,mode,b,lib)
            for m0 in [1,2,3,4,5]:assert np.array_equal(c(a,z,mr=m0),target)
            print(k,n,b,mode,c.stats['padded'],c.stats['flips'],'checks passed',flush=True)
if __name__=='__main__':verify(compiled(*sys.argv[1:]))
