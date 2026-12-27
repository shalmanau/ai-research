"""CY. Functional tests of inferred grouping on previously unseen operands."""
from pathlib import Path
import numpy as np
from intsafe.zero_pairs import cpu_function,decode,digits
from intsafe.transfer import weights,public_file,o,cpu_meta,sha
import ctypes as ct
import time,subprocess,json,sys,gzip,gc

def reference(folder):
    folder=Path(folder).resolve()
    lib=folder/'pairs-gold.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',
             str(Path(__file__).with_name('pairs_gold.cpp')),'-o',str(lib)],check=True)
    lib=ct.CDLL(str(lib))
    lib.gold.argtypes=[ct.c_void_p]*6+[ct.c_int]*4
    lib.gold.restype=ct.c_int
    def gold(x,w,z,mate=None):
        m,k=x.shape;kw,n=w.shape
        assert kw==k and x.dtype=='u1' and w.dtype=='i1' and k%2==0
        if mate is None:order=np.arange(k,dtype='i4')
        else:
            a=np.flatnonzero(mate>np.arange(k))
            order=np.column_stack((a,mate[a])).astype('i4').ravel()
        assert np.array_equal(np.sort(order),np.arange(k))
        x=np.ascontiguousarray(x);w=np.ascontiguousarray(w)
        y,u,v=(np.empty((m,n),'i4') for _ in range(3))
        assert not lib.gold(*(z.ctypes.data for z in [x,w,y,u,v,order]),m,k,n,z)
        if mate is None:return y,y,np.zeros_like(y)
        return y,u,v
    return gold

def run(dest,mode='all',source=None):
    import onnxruntime as rt
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def elapsed():return round(time.monotonic()-t0,5)
    gold=reference(Path.cwd() if not source else dest.parent)
    blob=Path(source).read_bytes() if source else public_file('s8')
    model=o.load_model_from_string(blob)
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,mode=mode,sha=sha(blob),
              schedules=[],evaluations=[],elapsed=elapsed())
    del blob
    def save():
        data['elapsed']=elapsed()
        b=json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
        tmp=dest.with_suffix('.partial')
        tmp.write_bytes(gzip.compress(b,mtime=0));tmp.replace(dest)
    catalogue={}
    for i,_,w in weights(model):
        catalogue.setdefault(w.shape,[]).append((i,w))
    assert sum(map(len,catalogue.values()))==38 and (768,3072) in catalogue and (3072,768) in catalogue
    for k,n in [(4,8),(62,31),(130,256)]:
        catalogue.setdefault((k,n),[])
    print('start',rt.__version__,list(catalogue),elapsed(),flush=True)
    # Both versions use the entire panel. Randomness is frozen by shape and order.
    g=np.random.default_rng(34915382)
    for (k,n),real in catalogue.items():
        assert k>0 and not k%2
        random=g.integers(-127,128,(k,n),dtype='i1')
        for permute in (False,True):
            perm=g.permutation(k).astype('i4') if permute else np.arange(k,dtype='i4')
            true=np.empty(k,'i4')
            true[perm[::2]]=perm[1::2];true[perm[1::2]]=perm[::2]
            for m in ((1,17) if mode=='smoke' else (1,2,17,64)):
                z=137
                x=g.integers(0,256,(m,k),dtype='u1')
                if m>1:x[1]=255
                if m>2:x[2]=137;x[3]=0;x[4]=128
                for flag in (False,True):
                    start=elapsed()
                    ev=cpu_function(flag,perm)
                    zero=np.full((m,k),255,'u1')
                    code=[];phase=[];err=None
                    def query(w):
                        y=ev(w,zero,255)
                        code.append(sha(y.astype('<i4').tobytes()))
                        phase.append(int(np.count_nonzero(y)))
                        return y
                    try:
                        mate=decode(k,n,query)
                        match='exact' if mate is None else 'target' if np.array_equal(mate,true) else 'other'
                    except ValueError as e:
                        err=str(e);match='invalid';mate=None
                    batch=dict(k=k,n=n,m=m,permute=permute,flag=flag)
                    ident=len(data['schedules'])
                    data['schedules'].append(dict(**batch,number=ident,mode=match,problem=err,
                        calls=len(code),codes=code,nonzero=phase,seconds=round(elapsed()-start,5),
                        mate=None if mate is None else mate.tolist()))
                    if err:continue
                    variants=[(-1,random)]
                    if m==17 and mode!='smoke':variants+=real
                    elif real:variants+=[real[0]]
                    for node,w in variants:
                        # Keep original signed entries for the prediction. Use {-127,...,127}
                        # for the independent sign reversal test.
                        raw=ev(w,x,z)
                        accurate,forecast,count=gold(x,w,z,mate)
                        w0=w
                        missing=int(np.count_nonzero(w==-128))
                        if missing:
                            w0=np.maximum(w,-127).astype('i1')
                            base=ev(w0,x,z)
                            count=gold(x,w0,z,mate)[2]
                        else:base=raw
                        negative=ev(-w0,x,z)
                        got=-base-negative
                        big=np.abs(raw-accurate)
                        # Extra independently rounded reference for the first two rows.
                        exact=((x[:2].astype('f8')-z)@w.astype('f8')).astype('i4')
                        assert np.array_equal(exact,accurate[:2])
                        data['evaluations'].append(dict(number=ident,node=node,cells=int(raw.size),
                            actual=sha(raw.astype('<i4').tobytes()),predicted=sha(forecast.astype('<i4').tobytes()),
                            wrong=int(np.count_nonzero(raw!=forecast)),errors=int(np.count_nonzero(big)),
                            peak=int(big.max()),events=int(count.sum()),readout=int(got.sum()),
                            minus128=missing,counter_errors=int(np.count_nonzero(count!=got))))
        save()
        print('shape',k,n,'minutes',round(elapsed()/60,3),'last',match,'totals',
              [sum(e[q] for e in data['evaluations']) for q in ['cells','wrong','errors','counter_errors']],flush=True)
    data['complete']=True;save()
    print('done',len(data['schedules']),elapsed(),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
