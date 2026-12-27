"""Numerical unit tests for U8 x S8 -> I32. All tests are made on our own operators.
The evaluator returns the output of one integer affine product for each given W, with
u == z == 255, weight offset == 0. No calibration corpus or instrumentation required.
"""
import numpy as np
from math import ceil
def digits(k):
    if not 2<=k<=16384 or k%2:raise ValueError('expected even K in 2..16384')
    d=1
    while k>64**d:d+=1
    return d

def probes(k,n):
    """Cover each input with each base-64 place. Last stripe repeats earlier columns."""
    d=digits(k)
    if n<=0:raise ValueError('N')
    index=np.arange(k,dtype='i4')[:,None]
    for j in range(0,d*k,n):
        c=np.arange(j,j+n)%(d*k)
        owner=c%k;place=c//k
        w=(-(1+((index>>(6*place))&63))).astype('i1')
        w[owner,np.arange(n)]=-128
        yield c,w

def decode(k,n,evaluate):
    """None means no evidence of clipping. A vector gives each mate in 0-based row order."""
    d=digits(k)
    lo=np.full(d*k,2147483647,'i4')
    hi=np.full(d*k,-2147483648,'i4')
    for c,w in probes(k,n):
        out=np.asarray(evaluate(w))
        if out.ndim!=2 or out.shape[1]!=n or out.dtype!=np.int32 or len(out)==0:
            raise ValueError('expected a nonempty int32 result matrix')
        np.minimum.at(lo,c,out.min(0));np.maximum.at(hi,c,out.max(0))
    if (lo!=hi).any():raise ValueError('repeated coordinate differs')
    if not np.any(lo):return None
    v=lo.astype('i8')+128
    if np.any((v%255!=0)|(v<255)|(v>64*255)):raise ValueError('unexpected clipping code')
    packed=(v//255-1).reshape(d,k)
    mate=np.sum(packed*(64**np.arange(d,dtype='i8'))[:,None],axis=0)
    j=np.arange(k)
    if (mate>=k).any() or (mate==j).any() or not np.array_equal(mate[mate],j):
        raise ValueError('result does not define a matching')
    return mate.astype('i4')

def cpu_function(prec=False,permutation=None):
    """Factory for synthetic CPUExecutionProvider MatMulInteger calls.
    Optional permutations are a controlled challenge and affect both operands.
    """
    import onnxruntime as rt
    from onnx import helper as H,numpy_helper as A,TensorProto as I
    opt=rt.SessionOptions()
    opt.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
    opt.inter_op_num_threads=opt.intra_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    if prec:opt.add_session_config_entry("session.x64quantprecision","1")
    def compute(w,x,z):
        k,n=w.shape
        if permutation is not None:
            p=np.asarray(permutation)
            if not np.array_equal(np.sort(p),np.arange(k)):raise ValueError('bad permutation')
            w=w[p];x=np.ascontiguousarray(x[:,p])
        refs=[A.from_array(np.ascontiguousarray(w),'W'),A.from_array(np.array(z,'u1'),'Az'),
              A.from_array(np.zeros(n,dtype='i1'),'Bz')]
        g=H.make_graph([H.make_node('MatMulInteger',['X','W','Az','Bz'],['Y'])],'synthetic',
            [H.make_tensor_value_info('X',I.UINT8,[None,k])],
            [H.make_tensor_value_info('Y',I.INT32,[None,n])],initializer=refs)
        m=H.make_model(g,ir_version=9,opset_imports=[H.make_opsetid('',17)])
        session=rt.InferenceSession(m.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
        return session.run(None,{'X':x})[0]
    return compute

def discover(k,n,m=1,prec=False):
    """Convenience public entry point for CPUExecutionProvider, reporting logical coordinates."""
    if not (1<=m<=1024 and 1<=n<=16384 and k*n<=33554432):
        raise ValueError('unsupported probe size')
    digits(k)
    x=np.full((m,k),255,'u1')
    ev=cpu_function(prec)
    mate=decode(k,n,lambda w:ev(w,x,255))
    if mate is None:kind='no_clipping_seen'
    elif np.array_equal(mate,np.arange(k)^1):kind='adjacent'
    else:kind='other_matching'
    return dict(shape=[m,k,n],precision_flag=prec,products=ceil(k*digits(k)/n),
        outcome=kind,mate=mate.tolist() if mate is not None else None)

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shape',nargs=3,metavar=('M','K','N'),type=int,default=[1,768,3072])
    p.add_argument('--flag',action='store_true')
    a=p.parse_args()
    m,k,n=a.shape
    print(json.dumps(discover(k,n,m,a.flag),indent=2))
