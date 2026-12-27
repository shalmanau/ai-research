"""ONNX Runtime binding for the AVX2 kernel. Transformation and graph registration are explicit."""
import numpy as np
from intsafe.accelerator import Packed,compiled
from intsafe.packing import weights
from intsafe.rewrite import sha,o,A,H
from pathlib import Path
import tempfile,subprocess,hashlib,time
HEADER='https://raw.githubusercontent.com/microsoft/onnxruntime/v1.18.1/include/onnxruntime/core/session/onnxruntime_c_api.h'
DIGEST='1e12ca259f96f6311bc7a4f66d8c61a7c158eeb1c341dd39be9dd1ebf1ef5b75'
def build(folder):
    import urllib.request
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    file=folder/'onnxruntime_c_api.h'
    if not file.exists():
        for i in range(3):
            try:
                with urllib.request.urlopen(HEADER,timeout=60) as f:d=f.read()
                if sha(d)!=DIGEST:raise RuntimeError('header mismatch')
                file.write_bytes(d);break
            except OSError:
                if i==2:raise
                time.sleep(2**i)
    if sha(file.read_bytes())!=DIGEST:raise RuntimeError('header mismatch')
    lib=folder/'paired.so'
    src=Path(__file__).parent
    subprocess.run(['g++','-std=c++17','-O3','-mavx2','-fno-strict-aliasing','-fPIC','-shared','-Wall','-Wextra',
        '-I',str(folder),str(src/'avx2.cpp'),str(src/'ort16.cpp'),'-o',str(lib)],check=True)
    return lib
def open_session(blob,so=None,option=False,level='ORT_ENABLE_ALL'):
    import onnxruntime as rt
    cfg=rt.SessionOptions()
    cfg.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
    cfg.intra_op_num_threads=1
    cfg.inter_op_num_threads=1
    cfg.graph_optimization_level=getattr(rt.GraphOptimizationLevel,level)
    cfg.add_session_config_entry('session.intra_op.allow_spinning','0')
    cfg.add_session_config_entry('session.inter_op.allow_spinning','0')
    if option:cfg.add_session_config_entry('session.x64quantprecision','1')
    if so:
        compiled(str(Path(so).resolve()))
        cfg.register_custom_ops_library(str(Path(so).resolve()))
    return rt.InferenceSession(blob,sess_options=cfg,providers=['CPUExecutionProvider'])
def convert(blob,so,mode='safe',block=128,mr=4,subset=None,cache=None,replace_rest=None):
    """Replace only symmetric constant rank-two MatMulInteger projections.
    Optional cache holds compiled weight layouts and must not be modified by the caller.
    """
    st=time.perf_counter();lib=compiled(str(Path(so).resolve()))
    if mr not in range(1,6):raise ValueError('unsupported group size')
    model=o.load_model_from_string(blob)
    g=model.graph
    prefix='__paired_'
    if any(v.domain=='lab.pairwise' for v in model.opset_import):raise ValueError('already a paired graph')
    before=set(t.name for t in g.initializer)
    names=before|{nm for q in g.node for nm in list(q.input)+list(q.output)}
    inputs=set(t.name for t in g.input)
    if any(s.startswith(prefix) for s in names|inputs):raise ValueError('reserved namespace in input model')
    changed={i:w for i,_,w in weights(model)}
    if not changed:raise ValueError('no eligible constant matrices')
    report=[]
    for i,op in enumerate(g.node):
        if i not in changed:continue
        real=mode if subset is None or i in subset else replace_rest
        if not real:continue
        if len(op.input)<3 or not op.input[2]:raise ValueError('missing zero point')
        if any(s in inputs for s in op.input[1::2]):raise ValueError('overridable weight')
        if op.domain not in ('','ai.onnx'):raise ValueError('unexpected custom op')
        w=changed[i]
        key=(sha(w.tobytes()),w.shape,real,block)
        if cache is not None and key in cache:p=cache[key]
        else:
            p=Packed(w,real,block,lib)
            if cache is not None:cache[key]=p
        ids=[op.input[0],op.input[2]]
        values=(*p.layout,np.asarray([p.k,p.n,p.block,p.numeric,mr],np.int32))
        for j,v in enumerate(values):
            name=prefix+str(i)+'_'+str(j)
            ids.append(name);g.initializer.append(A.from_array(v,name=name))
        report.append(dict(node=i,mode=real,k=p.k,n=p.n,**p.stats))
        replacement=H.make_node('PairedGemm',ids,list(op.output),name=prefix+'mat'+str(i),domain='lab.pairwise')
        op.CopyFrom(replacement)
    consumed={a for q in g.node for a in q.input}|{x.name for x in g.output}|inputs
    keep=[x for x in g.initializer if x.name in consumed]
    del g.initializer[:];g.initializer.extend(keep)
    model.opset_import.append(H.make_opsetid('lab.pairwise',1))
    o.checker.check_model(model)
    code=model.SerializeToString()
    return code,dict(mode=mode,block=block,mr=mr,mats=len(report),
             original=sum(r['original'] for r in report),packed=sum(r['weight_bytes'] for r in report),
             extra=sum(r['extra'] for r in report),padded=sum(r['padded'] for r in report),
             flips=sum(r['flips'] for r in report),params=sum(r['bytes'] for r in report),
             bytes=len(code),orig_bytes=len(blob),seconds=time.perf_counter()-st,
             sha=sha(code),digest=sha(blob),matrices=report)

def test(so):
    from intsafe.transfer import raw_graph,exact
    from intsafe.test_packing import saturate
    rng=np.random.default_rng(62549)
    n=0
    for m,k,out,b in [(11,28,33,16),(2,36,128,64),(9,64,3,128),(6,768,128,128)]:
        w=rng.integers(-128,128,(k,out),dtype='i1')
        a=rng.integers(0,256,(m,k),dtype='u1')
        a[0]=255;az=137
        gt=exact(a,w,az)
        for setting in ('direct','safe','reflect','shift','split'):
            blob,report=convert(raw_graph(w),so,setting,block=b)
            run=open_session(blob,so)
            actual=run.run(None,{'X':a})[0]
            agreed=gt if setting!='direct' else saturate(a,w,az)
            assert np.array_equal(agreed,actual)
            n+=actual.size
            print('ok',m,k,out,setting,'changed',int((actual!=gt).sum()),'flips',report['flips'],flush=True)
    print('ORT binding arithmetic cells',n,flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:test(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as td:test(build(td))
