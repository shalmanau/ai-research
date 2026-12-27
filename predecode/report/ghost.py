#!/usr/bin/env python3
"""A real model remembers a rejected word. Standalone replay, no repository needed.

python -m pip install numpy onnxruntime==1.24.4 onnx==1.20.1 tokenizers==0.22.2 pyarrow
python ghost.py
python ghost.py --offline --repair
python ghost.py --offline --document 2085
python ghost.py --offline --document 2569 --mass 16 --only-mass --repair
python ghost.py --offline --document 674 --mass 3 --temperature 0.5 --only-mass
python ghost.py --model qwen --document 135
python ghost.py --write-verifier verify8.onnx --width 8

Public pinning data and original code only. Default download about 141 MB.
Default cache ~/.cache/ghost-int8. CPU results may differ across hosts.
An exported graph is for verification windows of the specified width only.
"""
import time,os,struct,zlib,base64
from fractions import Fraction
from functools import lru_cache
BITS=76
UNIT=1<<BITS
from collections import Counter,defaultdict
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,onnx as o
from onnx import helper as H,numpy_helper as A,TensorProto as I


CATALOG={'data': ['https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/en/test/en.parquet', 1157764, '99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7'], 'smol': {'files': {'config.json': ['https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/config.json', 976, '88f5d2bbac13e61d28787184fa1aa13b7f81f7bda7c3869ece8a8930c27cc5ed'], 'onnx/model_int8.onnx': ['https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/onnx/model_int8.onnx', 135658354, '0fab87142e3eb1fcacb881f8282e7473e62ad66920c347b81f088da6fda2da37'], 'tokenizer.json': ['https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/tokenizer.json', 3522656, '7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7']}, 'model': 'onnx-community/SmolLM2-135M-Instruct-ONNX', 'revision': 'b8a5c0f183b78c55955a5364f610c36668b5e681'}, 'qwen': {'files': {'config.json': ['https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/config.json', 678, '777e01f0fbb3346eb229cb6fb278ed6533c1e4dcb9ebf4bed0f6e94ef17fa1b5'], 'onnx/model_int8.onnx': ['https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx', 512096557, '41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100'], 'tokenizer.json': ['https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/tokenizer.json', 7031673, 'a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf']}, 'model': 'onnx-community/Qwen2.5-0.5B-Instruct', 'revision': '22942cb7d7ba4cc81bb4673549ca4d4614469b5e'}}

def sha(data):return hashlib.sha256(data).hexdigest()

def session(blob,prec=True,threads=1):
    opt=rt.SessionOptions()
    opt.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=threads;opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.add_session_config_entry("session.inter_op.allow_spinning","0")
    if prec:opt.add_session_config_entry("session.x64quantprecision","1")
    return rt.InferenceSession(blob,sess_options=opt,providers=['CPUExecutionProvider'])

def blank(sess,cfg):
    res={}
    for inp in sess.get_inputs():
        if not inp.name.startswith('past_key_values.'):continue
        sh=inp.shape
        assert len(sh)==4 and inp.type=='tensor(float)'
        h=sh[1] if isinstance(sh[1],int) else cfg['num_key_value_heads']
        d=sh[3] if isinstance(sh[3],int) else cfg.get('head_dim',cfg['hidden_size']//cfg['num_attention_heads'])
        res[inp.name]=np.zeros((1,h,0,d),'f4')
    assert len(res)==2*cfg['num_hidden_layers']
    return res

def forward(sess,kv,tokens,cache=False):
    past=next(iter(kv.values())).shape[2]
    u=np.array(tokens,dtype='i8')[None,:]
    z={'input_ids':u,'position_ids':np.arange(past,past+len(tokens),dtype='i8')[None,:],
       'attention_mask':np.ones((1,past+len(tokens)),dtype='i8'),**kv}
    now=time.perf_counter()
    if cache:
        out=sess.run(None,z)
        seconds=time.perf_counter()-now
        values={a.name:b for a,b in zip(sess.get_outputs(),out)}
        result=values.pop('logits')
        kv={k.replace('present.','past_key_values.'):v for k,v in values.items()}
        assert len(kv)>0 and all(r.shape[2]==past+len(tokens) for r in kv.values())
    else:
        result=sess.run(['logits'],z)[0];seconds=time.perf_counter()-now
    assert result.dtype=='f4' and result.shape[:2]==(1,len(tokens)) and np.isfinite(result).all()
    return result[0],kv,seconds

def top(u,k=3):
    key=np.argpartition(u,-k)[-k:]
    return sorted(map(int,key),key=lambda j:(-u[j],j))

def record(u):
    i=top(u,2)
    return dict(token=int(u.argmax()),gap=float(u[i[0]])-float(u[i[1]]),hash=sha(u.tobytes()),second=i[1])

def score(z,ref):
    a=z.astype('f8');b=ref.astype('f8')
    p=np.exp(a-a.max());q=np.exp(b-b.max())
    return dict(**record(z),linf=float(abs(a-b).max()),tv=float(abs(p/p.sum()-q/q.sum()).sum()*.5))

def state_hash(kv):
    h=hashlib.sha256()
    for k in sorted(kv):
        h.update(k.encode());h.update(kv[k].tobytes())
    return h.hexdigest()

def cropped(z,C):
    # Check every byte of the input cache independently of the fresh token.
    out={}
    assert sorted(z)==sorted(C)
    for k,v in z.items():
        assert v.shape[2]==C[k].shape[2]+2
        assert np.array_equal(v[:,:,:-2].view('u4'),C[k].view('u4'))
        out[k]=v[:,:,:-1].copy()
    return out

def restore(offer,actual):
    assert set(offer)==set(actual)
    result={k:np.concatenate((v[:,:,:-1],actual[k][:,:,-1:]),axis=2) for k,v in offer.items()}
    assert state_hash(result)==state_hash(actual)
    return result

def compare_caches(c,d):
    diffs=[]
    for k,x in sorted(c.items(),key=lambda z:(int(z[0].split('.')[1]),z[0])):
        y=d[k]
        assert np.array_equal(x[:,:,:-1].view('u4'),y[:,:,:-1].view('u4'))
        u=x[:,:,-1];v=y[:,:,-1]
        diffs.append([k,int(np.count_nonzero(u.view('u4')!=v.view('u4'))),float(abs(u-v).max())])
    first=next((k for k,d,_ in diffs if d),None)
    return dict(maximum=max(x[2] for x in diffs),changed=sum(x[1] for x in diffs),first=first,
                layers=[x[1] for x in diffs],length=next(iter(c.values())).shape[2])

def check(net,proposal,C,a,b,c,r,cache):
    result=[];K=[]
    for q in (b,c):
        f,z,elapsed=forward(proposal,C,[a,q],True)
        trimmed=cropped(z,C)
        K.append(trimmed)
        result.append(dict(query=q,pred=record(f[0]),kv=state_hash(trimmed),time=elapsed))
    u,v=K
    ok=all(z['pred']['token']==r and r!=z['query'] for z in result)
    rec=dict(trials=result,eligible=ok,retained=compare_caches(u,v),from_clean=[compare_caches(k,cache)['changed'] for k in K])
    if not ok:return rec
    # Hold the correction fixed. The proposed second token was dropped. Every
    # subsequent model call takes only one new token and the current cache.
    x=r;steps=[]
    for t in range(4):
        left,u,tl=forward(net,u,[x],True)
        right,v,tr=forward(net,v,[x],True)
        l=record(left[0]);j=score(right[0],left[0])
        steps.append(dict(word=x,left=l,right=j,seconds=[tl,tr]))
        if l['token']!=j['token']:break
        x=l['token']
    rec['steps']=steps
    rec['changed']=steps[-1]['left']['token']!=steps[-1]['right']['token']
    # Restore a only, not the entire cache. Verify downstream equality on the two paths.
    rec['reset']=[]
    for k in K:
        repaired=restore(k,cache)
        out,_,elapsed=forward(net,repaired,[r],True)
        rec['reset'].append(record(out[0]))
    assert rec['reset'][0]==rec['reset'][1]
    return rec

def rounded(v,token):
    # A reversible compressed histogram of rounded-up differences in units of 1/4096.
    # This exports neither model coefficients nor input token IDs.
    d=np.ceil(np.nextafter((v.astype('f8')-float(v[token]))*4096.,np.inf))
    d[v==v[token]]=0
    assert np.max(abs(d))<2**31
    k,n=np.unique(d.astype(np.int32),return_counts=True)
    b=np.c_[k,n].astype('<i4').tobytes()
    return base64.b64encode(zlib.compress(b,9)).decode()

def exp_up(i):
    # x=i/4096. exp(x) <= (1-x/2**24)**(-2**24) for x<2**24 by log(1-u)<=-u.
    # Round the reciprocal up by integer division, then each square upwards.
    den=(1<<36)-i
    assert den>0
    v=((UNIT<<36)+den-1)//den
    assert 0<v<2*UNIT and -2**31<=i<2**31
    for _ in range(24):
        v=(v*v+UNIT-1)>>BITS
    return v

def verify_histogram(obj,size,mul=1,div=1):
    raw=zlib.decompress(base64.b64decode(obj['upper_histogram'],validate=True))
    assert 0<len(raw)<=size*8 and len(raw)%8==0
    count=0;upper=0
    prev=-2**31-1;has_zero=False
    for k,n in struct.iter_unpack('<ii',raw):
        assert k>prev and n>0 and -40000000<k<40000000
        count+=n;upper+=n*exp_up((k*mul+div-1)//div)
        if k==0:has_zero=True
        prev=k
    assert count==size and has_zero
    return Fraction(UNIT,upper)

def rewrite_window(blob,window,split=True,scope=None):
    """Build the verification graph for a single example with a fixed token count.
    scope is an optional set of DQL indices (0-based) to give local scales to.
    All other projections use the same zero transfer, preserving global calibration.
    """
    if not 1<=window<=64:raise ValueError('window must be in [1,64]')
    from onnx.external_data_helper import uses_external_data
    m=o.load_model_from_string(blob)
    opset=next(q.version for q in m.opset_import if q.domain=='')
    if not 13<=opset<=24:raise ValueError('opset')
    g=m.graph
    init={p.name:p for p in g.initializer}
    if any(uses_external_data(q) or len(q.external_data) for q in init.values()):raise ValueError('external')
    if g.sparse_initializer or m.functions or m.training_info:raise ValueError('flat dense graph required')
    inp={p.name for p in g.input}
    if 'input_ids' not in inp:raise ValueError('expected a decoder')
    used=inp|set(init)|{s for op in g.node for s in [*op.input,*op.output]}
    prefix='__cz.'
    while any(s.startswith(prefix) for s in used):prefix+='_'
    if any(a.type in (o.AttributeProto.GRAPH,o.AttributeProto.GRAPHS)
           for q in g.node for a in q.attribute):raise ValueError('subgraphs')
    new=[];done=set();parents={};mats=0;cal=0;local=0;hist=Counter()
    child=defaultdict(list)
    for op in g.node:
        for i,k in enumerate(op.input):child[k].append((op.op_type,i))
    def const(name,b):
        g.initializer.append(A.from_array(np.asarray(b),prefix+name));return prefix+name
    def add(op,args,outputs,**kw):
        new.append(H.make_node(op,args,outputs,name=prefix+'o'+str(len(new)),**kw))
    def cast(src,dst,dtype):add('Cast',[src],[dst],to=dtype)
    zero=const('origin',np.uint8(0))
    one=const('axes',np.array([0,1],np.int64))
    lengths=const('blocks',np.ones(window,dtype='i8'))
    for i,op in enumerate(g.node):
        if op.op_type=='DynamicQuantizeLinear' and not op.domain:
            q,s,z=op.output;p=prefix+str(i)+'.'
            if not child[q] or any(t!=('MatMulInteger',0) for t in child[q]) or any(t!=('MatMulInteger',2) for t in child[z]):
                raise ValueError('unsupported activation use '+op.name)
            if any(k[0]!='Mul' for k in child[s]):raise ValueError('scale consumer')
            if any(t.name in {q,s,z} for t in g.output):raise ValueError('exported dynamic scale')
            j=cal;cal+=1
            if split and (scope is None or j in scope):
                local+=1
                parts=[p+'x.'+str(t) for t in range(window)]
                add('Split',[op.input[0],lengths],parts,axis=-2)
                qs=[];ss=[];zs=[]
                for t,src in enumerate(parts):
                    stem=p+'slot.'+str(t)+'.'
                    q0=stem+'q';s0=stem+'s';z0=stem+'z'
                    add('DynamicQuantizeLinear',[src],[q0,s0,z0])
                    add('Unsqueeze',[s0,one],[s0+'.m'])
                    add('Unsqueeze',[z0,one],[z0+'.m'])
                    qs.append(q0);ss.append(s0+'.m');zs.append(z0+'.m')
                add('Concat',qs,[q],axis=-2)
                add('Concat',ss,[s],axis=0)
                add('Concat',zs,[z],axis=0)
                done.update([s,z])
            else:new.append(op)
            cast(z,p+'i',I.INT32)
            parents[q]=(z,p+'i')
        elif op.op_type=='MatMulInteger' and not op.domain and op.input[0] in parents:
            x,b,z=op.input[:3];zb=op.input[3] if len(op.input)>3 else ''
            if parents[x][0]!=z or b not in init or b in inp:raise ValueError('weight')
            if zb and (zb not in init or zb in inp):raise ValueError('dynamic offset')
            w=A.to_array(init[b])
            if w.dtype!='i1' or w.ndim!=2 or w.shape[0]>16384 or (zb and np.any(A.to_array(init[zb])!=0)):
                raise ValueError('symmetric int8 static weights required')
            p=prefix+str(i)+'.'
            args=list(op.input);args[2]=zero
            s=const('w.'+str(i),w.sum(0,dtype=np.int32))
            add('MatMulInteger',args,[p+'raw'])
            add('Mul',[parents[x][1],s],[p+'offset'])
            add('Sub',[p+'raw',p+'offset'],list(op.output))
            mats+=1;hist[str(w.shape)]+=1
        else:new.append(op)
    if not mats or not cal or mats!=sum(1 for op in g.node if op.op_type=='MatMulInteger'):
        raise ValueError('unsupported integer matrix topology')
    del g.node[:];g.node.extend(new)
    # Intermediate scale shapes change, including the output of the scale product.
    del g.value_info[:]
    if not local:
        retained=[p for p in g.initializer if p.name not in (one,lengths)]
        del g.initializer[:];g.initializer.extend(retained)
    o.checker.check_model(m)
    code=m.SerializeToString()
    return code,dict(matmuls=mats,quantizers=cal,local=local,window=window,bytes=len(code),matrix_shapes=dict(hist))

def ragged(code,k,head=True,aligned=False):
    model=o.load_model_from_string(code);g=model.graph
    before={s:i for i,op in enumerate(g.node) for s in op.output}
    init={p.name:p for p in g.initializer}
    consumers=defaultdict(list)
    for i,op in enumerate(g.node):
        for s in op.input:consumers[s].append(i)
    p='__da_';nodes=[];count=0;tails=0;skip=set();found={}
    assert not any(w.startswith(p) for op in g.node for w in [*op.input,*op.output])
    def num(key,x):
        key=p+key
        g.initializer.append(A.from_array(np.asarray(x,dtype='i8'),key))
        return key
    shape=num('ones',np.ones(k,dtype='i8'))
    axis={-1:num('col',[-1]),-2:num('row',[-2])};zero=num('first',[0])
    ends={t:num('end'+str(t),[t+1-k]) for t in range(k-1)}
    def emit(kind,args,out,**kw):
        nodes.append(H.make_node(kind,args,out,name=p+'op'+str(len(nodes)),**kw))
        return out[0]
    def split(src,key):
        arr=[key+str(j) for j in range(k)];emit('Split',[src,shape],arr,axis=-2);return arr
    def part(src,t,a,n):
        return src if t==k-1 else emit('Slice',[src,zero,ends[t],axis[a]],[n])
    def after(i,kind):
        nxt=consumers[g.node[i].output[0]]
        if len(nxt)==1 and g.node[nxt[0]].op_type==kind:return nxt[0]
        raise ValueError([i,g.node[i].name,kind,nxt])
    for i,op in enumerate(g.node):
        if op.op_type=='MatMul' and op.name.endswith('/self_attn/MatMul'):
            a=after(i,'Add');b=after(a,'Softmax');c=after(b,'MatMul')
            assert g.node[c].input[0]==g.node[b].output[0]
            m=next(z for z in g.node[a].input if z!=op.output[0])
            assert all(t.name!='axis' or t.i in (-1,3) for t in g.node[b].attribute)
            skip.update([i,a,b])
            q,kt=op.input;scales=None
            if aligned:
                # DC. Split before BOTH Mul and the final key transpose. This
                # preserves the optimization pattern, not just its real-valued formula.
                qm,km=[g.node[before[s]] for s in op.input]
                assert qm.op_type==km.op_type=='Mul'
                assert all(len(consumers[t])==1 for t in (q,kt,km.input[0]))
                tr=g.node[before[km.input[0]]]
                assert tr.op_type=='Transpose' and list(tr.attribute[0].ints)==[0,1,3,2]
                scales=(qm.input[1],km.input[1])
                assert all(t in init and A.to_array(init[t]).size==1 for t in scales)
                skip.update([before[q],before[kt],before[km.input[0]]])
                q,kt=qm.input[0],tr.input[0]
            found[c]=(q,kt,m,g.node[c].input[1],scales)
    for i,op in enumerate(g.node):
        if i in skip:continue
        key=p+str(i)+'.'
        if i in found:
            q,kt,mask,v,scales=found[i]
            rows=split(q,key+'q');mr=split(mask,key+'m')
            output=[]
            for j in range(k):
                stem=key+'slot'+str(j)+'.'
                query=rows[j]
                if not aligned:keys=part(kt,j,-1,stem+'kt')
                else:
                    raw=part(kt,j,-2,stem+'k')
                    kt0=emit('Transpose',[raw],[stem+'kt'],perm=[0,1,3,2])
                    keys=emit('Mul',[kt0,scales[1]],[stem+'scaled_k'])
                    query=emit('Mul',[query,scales[0]],[stem+'scaled_q'])
                bias=part(mr[j],j,-1,stem+'mask')
                vals=part(v,j,-2,stem+'v')
                prod=emit('MatMul',[query,keys],[stem+'score'])
                score=emit('Add',[prod,bias],[stem+'biased'])
                prob=emit('Softmax',[score],[stem+'p'],axis=-1)
                output.append(emit('MatMul',[prob,vals],[stem+'r']))
            emit('Concat',output,list(op.output),axis=-2);count+=1
        elif head and op.op_type=='MatMul' and op.output[0]=='logits':
            x,w=op.input;u=split(x,key+'r')
            out=[emit('MatMul',[s,w],[key+'c'+str(j)]) for j,s in enumerate(u)]
            emit('Concat',out,['logits'],axis=-2);tails+=1
        else:nodes.append(op)
    assert count>0 and (not head or tails==1)
    del g.node[:];g.node.extend(nodes)
    o.checker.check_model(model)
    return model.SerializeToString(),dict(attentions=count,heads=tails,graph_nodes=len(nodes))

"""Application portion for the standalone offline/online reproduction.
Use python -m intsafe.package_example to generate report/ghost.py.
"""
import argparse,json,os,tempfile,hashlib,urllib.request
from pathlib import Path
import numpy as np
import onnxruntime as rt
def retrieve(entry,path,offline):
    url,size,h=entry
    def audit(p):
        if not p.is_file() or p.stat().st_size!=size:raise RuntimeError('wrong size: '+str(p))
        with open(p,'rb') as f:
            s=hashlib.sha256()
            for chunk in iter(lambda:f.read(1024*1024),b''):s.update(chunk)
        if s.hexdigest()!=h:raise RuntimeError('wrong SHA-256: '+str(p))
        return p
    if path.exists():return audit(path)
    if offline:raise FileNotFoundError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    print('Downloading',path.name,'(%.1f MB)'%(size/1e6),flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest=Path(tmp)/'download'
        with urllib.request.urlopen(url,timeout=180) as response,open(dest,'xb') as f:
            for chunk in iter(lambda:response.read(1<<20),b''):f.write(chunk)
        audit(dest)
        os.link(dest,path)
    return path
def demo():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description='Verify a rejected speculative token on a real INT8 ONNX causal LM.')
    parser.add_argument('--model',choices=['smol','qwen'],default='smol')
    parser.add_argument('--document',type=int,help='zero-based row of LAMBADA en/test')
    parser.add_argument('--prompt',help='optional plain-text prefix instead of the public test document')
    parser.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'ghost-int8')
    parser.add_argument('--offline',action='store_true',help='refuse network access')
    parser.add_argument('--repair',action='store_true',help='also try the fused and position-local 2-token verifier')
    parser.add_argument('--write-verifier',type=Path,help='write the new verifier graph exclusively')
    parser.add_argument('--width',type=int,choices=[2,8],default=2,help='exported verification width, 2 by default')
    parser.add_argument('--check',action='store_true',help='test the example from the paper on a matching CPU')
    parser.add_argument('--mass',type=int,choices=range(2,33),metavar='N',help='sum N candidate masses with full softmax denominators, 2 to 32')
    parser.add_argument('--temperature',type=str,default='1',help='temperature for --mass, from 0.05 to 10')
    parser.add_argument('--only-mass',action='store_true',help='omit the rejected-word test')
    args=parser.parse_args()
    if args.only_mass and (not args.mass or args.check):parser.error('--only-mass needs --mass and excludes --check')
    if args.mass:
        try:temperature=Fraction(args.temperature)
        except (ValueError,ZeroDivisionError):parser.error('invalid temperature')
        if not Fraction(1,20)<=temperature<=10:parser.error('use 0.05 to 10')
    if args.document is not None and args.prompt is not None:parser.error('choose one prompt source')
    if args.check and (args.prompt is not None or args.document not in (None,2441) or args.model!='smol'):
        parser.error('--check uses SmolLM2, document 2441')
    if args.write_verifier and args.write_verifier.exists():raise FileExistsError(args.write_verifier)
    tag=args.model;root=args.cache
    row=args.document if args.document is not None else (2441 if tag=='smol' else 135)
    manifest=CATALOG[tag];files=manifest['files']
    def fetch(k):return retrieve(files[k],root/(tag+'-'+k.split('/')[-1]),args.offline)
    print(manifest['model'],rt.__version__,'CPUExecutionProvider, one thread, greedily decoded')
    tok=Tokenizer.from_file(str(fetch('tokenizer.json')))
    cfg=json.loads(fetch('config.json').read_text())
    if args.prompt is None:
        import pyarrow.parquet as pq
        p=retrieve(CATALOG['data'],root/'lambada.parquet',args.offline)
        data=pq.ParquetFile(p).read(columns=['text'],use_threads=False).column('text')
        if not 0<=row<len(data):raise IndexError(row)
        ids=tok.encode(data[row].as_py(),add_special_tokens=False).ids[:32]
        print('Document',row,'prefix',len(ids),'tokens')
    else:
        ids=tok.encode(args.prompt,add_special_tokens=False).ids
        if not 1<=len(ids)<=512:parser.error('use 1 to 512 tokens')
    def word(t):return tok.decode([t],skip_special_tokens=False)
    m=fetch('onnx/model_int8.onnx')
    print('model SHA-256 verified',files['onnx/model_int8.onnx'][2],flush=True)
    base=session(str(m),True,1)
    z,C,_=forward(base,blank(base,cfg),ids,True)
    p=state_hash(C);a=int(z[-1].argmax())
    ref,K,_=forward(base,C,[a],True)
    r,b,c=top(ref[0])
    def test(name,model):
        print('\n'+name)
        print('same prefix cache',p)
        print('visible token',repr(word(a)),'ordinary next choice',repr(word(r)))
        mappings=[]
        for t in (r,b,c):
            f,_,_=forward(model,C,[a,t]);q=record(f[0])
            ok='ACCEPTED' if q['token']==t else 'rejected'
            print('  proposal',repr(word(t)),'->',repr(word(q['token'])),ok,'gap=%.6f'%q['gap'])
            mappings.append(q['token'])
        w=check(base,model,C,a,b,c,r,K)
        assert mappings[1:]==[t['pred']['token'] for t in w['trials']]
        assert state_hash(C)==p
        print('cache elements changed after cropping:',w['retained']['changed'])
        for t in w['trials']:print('  retained KV for',repr(word(t['query'])),t['kv'])
        text=[]
        if w['eligible']:
            for j,side in enumerate(('left','right')):
                pieces=[a,r]+[step[side]['token'] for step in w['steps']]
                text.append(tok.decode(pieces,skip_special_tokens=False))
                print('  discarded',repr(word((b,c)[j])),'->',repr(text[-1]))
            rev=check(base,model,C,a,c,b,r,K)
            for x,y in zip(w['steps'],rev['steps']):
                assert x['left']['hash']==y['right']['hash'] and x['right']['hash']==y['left']['hash']
            assert len(rev['steps'])==len(w['steps'])
            print('Reverse order agreed. After restoring one row, next logit hashes agree:',w['reset'][0]['hash'])
        else:
            print('The two offers do not both yield the canonical correction. No conditional comparison.')
        return w,text
    def measure(name,model):
        if not args.mass:return
        mult=1/temperature
        def prob(u,t):
            z=u.astype('f8')
            e=np.exp((z-z.max())/float(temperature))
            return float(e[t]/e.sum())
        chosen=top(ref[0],args.mass)
        evidence=Fraction(0)
        numerical=0.;control=0.
        print('\n'+name+' | full denominators | T =',float(temperature))
        print('  Offered token / one-step probability / block probability')
        hashes=set()
        for b0 in chosen:
            v,_,_=forward(model,C,[a,b0])
            assert len(v)==2 and np.isfinite(v).all() and len(v[0])==len(ref[0])
            hashes.add(sha(v[0].tobytes()))
            entry={'upper_histogram':rounded(v[0],b0)}
            lower=verify_histogram(entry,len(v[0]),mult.numerator,mult.denominator)
            p0,p1=prob(ref[0],b0),prob(v[0],b0)
            assert float(lower)<=p1+1e-12
            print('  %s  %.8f  %.8f'%(repr(word(b0)),p0,p1))
            evidence+=lower;numerical+=p1;control+=p0
        assert state_hash(C)==p and control<=1+1e-12
        units=evidence.numerator*10**12//evidence.denominator
        print('distinct first logit vectors',len(hashes),'out of',args.mass,'| vocab',len(v[0]))
        print('one-step sum %.9f  block sum %.9f'%(control,numerical))
        print('certified block sum >= %d / 10^12'%units)
        print('CERTIFIED EXCESS' if evidence>1 else 'No excess certified by this subset.')
    measure('Original',base)
    if not args.only_mass:w,text=test('Original graph',base)
    if args.check:
        assert text==["I don't think","I don't know"],'different result in this runtime or on this CPU'
    if args.repair or args.write_verifier:
        for k in sorted(({2} if args.repair else set())|({args.width} if args.write_verifier else set())):
            print('Building aligned verifier, width',k,flush=True)
            blob,details=rewrite_window(m.read_bytes(),k)
            graph,how=ragged(blob,k,True,True)
            del blob
            print('preserved integer matmuls',details['matmuls'],'attention blocks',how['attentions'])
            if k==2 and args.repair:
                q=session(graph,True,1)
                measure('Aligned',q)
                if not args.only_mass:result,_=test('Aligned verification graph',q)
                if not args.only_mass:print('Retained KV differences vs one-token reference',result['from_clean'])
                if args.check:assert result['eligible'] and not result['changed'] and result['from_clean']==[0,0]
            if k==args.width and args.write_verifier:
                with args.write_verifier.open('xb') as f:f.write(graph)
                print('wrote',args.write_verifier,sha(graph))
if __name__=='__main__':demo()
