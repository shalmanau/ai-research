"""AVX2 wall time including activations, all corrections and returning results, excluding offline conversion."""
import gc,time,sys,random
import numpy as np
from intsafe.accelerator import Packed,compiled
from intsafe.fused import open_session
from intsafe.runner import write
from intsafe.transfer import cpu_meta,o,weights,sha,exact,raw_graph,public_file
from pathlib import Path
import onnxruntime as rt
def micro(blob,so,dst,reps=7,ms=(1,16,128,512),quick=False):
    data=dict(input_sha=sha(blob),library=sha(Path(so).read_bytes()),host=cpu_meta(),version=rt.__version__,reps=reps,rows=[])
    rng=np.random.default_rng(744576)
    order=random.Random(916198)
    model=o.load_model_from_string(blob)
    visited=set()
    lib=compiled(str(Path(so).resolve()))
    for i,op,w in weights(model):
        if w.shape not in ((768,768),(768,3072),(3072,768)) or w.shape in visited:continue
        visited.add(w.shape)
        k,n=w.shape
        def ort(s):return lambda x:s.run(None,{'X':x})[0]
        def custom(p):return lambda x:p(x,137,4)
        g=raw_graph(w);u=raw_graph(w,to_unsigned=True)
        methods=dict(ordinary=ort(open_session(g)),flag=ort(open_session(g,option=True)),widen=ort(open_session(u)))
        packed={s:Packed(w,s,128,lib) for s in ('direct','safe','reflect','shift','split')}
        for mode,p in packed.items():methods[mode]=custom(p)
        for m in ms:
            a=rng.integers(0,256,(m,k),dtype='u1')
            a[0]=255
            if m>1:a[1]=0
            reference=exact(a,w,137)
            row=dict(node=i,k=k,n=n,m=m,errors={},times={},stats={q:p.stats for q,p in packed.items()},orders=[])
            for mode,f in methods.items():
                result=f(a)
                row['errors'][mode]=int((result!=reference).sum())
                if mode not in ('ordinary','direct'):assert np.array_equal(result,reference),(mode,w.shape,m)
                row['times'][mode]=[]
            # Average a fixed number of calls within each repetition. Same inputs for all methods.
            loops=1 if quick else min(48,max(1,36_000_000//(m*k*n)))
            row['loops']=loops
            for rep in range(reps):
                keys=list(methods)
                if rep%2:keys=row['orders'][-1][::-1]
                else:order.shuffle(keys)
                row['orders'].append(keys)
                for key in keys:
                    f=methods[key]
                    st=time.perf_counter_ns()
                    for _ in range(loops):f(a)
                    row['times'][key].append((time.perf_counter_ns()-st)/loops*1.e-9)
            data['rows'].append(row)
            print('trial',i,m,k,n,'errors',row['errors']['ordinary'],'ms',{s:round(np.median(v)*1e3,3) for s,v in row['times'].items()},flush=True)
            write(dst,data)
        if quick:break
    if not quick:assert len(visited)==3
    return data
if __name__=='__main__':
    dst,so=sys.argv[1:3]
    micro(public_file('s8'),so,dst,**(dict(ms=(1,16),reps=2,quick=True) if len(sys.argv)>3 else {}))
