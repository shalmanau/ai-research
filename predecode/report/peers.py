#!/usr/bin/env python3
"""Seven different neighbors, same batch size, same slot. A real CPU model.
python -m pip install numpy onnxruntime==1.24.4 onnx==1.20.1 tokenizers==0.22.2 pyarrow
python peers.py --repair
python peers.py --offline --check --repair
python peers.py --model qwen --repair
python peers.py --write-batch fixed8.onnx
python peers.py --fast --repair --write-batch local8.onnx
python peers.py --prompt "at least thirty-two tokens of plain text here ..." --repair

Verifies all downloaded files. No telemetry. No prompt text is sent.
Default download about 141 MB, cache shared with ghost.py. CPU behavior may vary.
The exported graph requires exactly eight independent, equal-length requests.
"""
import argparse,json,os,tempfile,hashlib,urllib.request,time
from pathlib import Path
from collections import Counter,defaultdict
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,onnx as o,onnxruntime as rt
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

def state_hash(kv):
    h=hashlib.sha256()
    for k in sorted(kv):
        h.update(k.encode());h.update(kv[k].tobytes())
    return h.hexdigest()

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

def clients(blob,group=8):
    code,meta=rewrite_window(blob,group)
    m=o.load_model_from_string(code);del code
    g=m.graph;p='__cz.'
    ax=next(z for z in g.initializer if z.name==p+'axes')
    assert list(A.to_array(ax))==[0,1]
    ax.CopyFrom(A.from_array(np.asarray([0,1,2],dtype='i8'),p+'axes'))
    nodes=[];cuts=0;join=0;head=0
    for op in g.node:
        if op.name.startswith(p) and op.op_type in ('Split','Concat'):
            attr=next(q for q in op.attribute if q.name=='axis')
            if attr.i==-2:
                attr.i=0
                cuts+=int(op.op_type=='Split')
                join+=int(op.op_type=='Concat')
        if op.op_type=='MatMul' and op.output[0]=='logits':
            head+=1
            X=[p+f'row{j}.X' for j in range(group)];Y=[p+f'row{j}.Y' for j in range(group)]
            nodes.append(H.make_node('Split',[op.input[0],p+'blocks'],X,name=p+'cut',axis=0))
            for j in range(group):
                nodes.append(H.make_node('MatMul',[X[j],op.input[1]],[Y[j]],name=p+f'project{j}'))
            nodes.append(H.make_node('Concat',Y,['logits'],axis=0,name=p+'join'))
        else:nodes.append(op)
    assert cuts==join==meta['quantizers'] and head==1
    del g.node[:];g.node.extend(nodes)
    o.checker.check_model(m)
    result=m.SerializeToString()
    return result,dict(meta,layout='per-request',axes=[0,1,2],bytes=len(result))

def generate(net,cfg,tok,items,limit=16):
    eos=cfg['eos_token_id']
    if not isinstance(eos,list):eos=[eos]
    B=len(items);C={k:np.repeat(x,B,axis=0) for k,x in blank(net,cfg).items()}
    ids=np.asarray([r[:32] for _,r in items],dtype='i8')
    docs=[dict(document=int(key),ids_digest=sha(row.tobytes()),words=[],logits=[],kv=[]) for (key,_),row in zip(items,ids)]
    times=[]
    for j in range(limit):
        past=next(iter(C.values())).shape[2]
        n=ids.shape[1];total=past+n
        feed={'input_ids':ids,'position_ids':np.tile(np.arange(past,total,dtype='i8'),(B,1)),
              'attention_mask':np.ones((B,total),dtype='i8'),**C}
        t=time.perf_counter();z=net.run(None,feed);times.append(time.perf_counter()-t)
        d={k.name:x for k,x in zip(net.get_outputs(),z)}
        y=d.pop('logits')
        assert y.shape==(B,n,cfg['vocab_size']) and np.isfinite(y).all()
        before=C
        C={k.replace('present.','past_key_values.'):v for k,v in d.items()}
        assert all(v.shape[0]==B and v.shape[2]==total and np.array_equal(v[:,:,:past].view('u4'),before[k].view('u4')) for k,v in C.items())
        ids=y[:,-1].argmax(1).astype('i8')[:,None].copy()
        for b,row in enumerate(docs):
            row['words'].append(int(ids[b,0]))
            row['logits'].append(sha(y[b].tobytes()))
            row['kv'].append(state_hash({k:v[b:b+1,:,past:] for k,v in C.items()}))
    for row in docs:
        stop=next((k for k,i in enumerate(row['words']) if i in eos),limit)
        w=row['words'][:stop]
        row.update(stop=stop,visible=sha(tok.decode(w,skip_special_tokens=True).encode()),natural=sha(np.asarray(w,'<i4').tobytes()))
    return dict(times=times,docs=docs)

def cross(blob,split_head):
    m=o.load_model_from_string(blob)
    g=m.graph;p='__cz.'
    if split_head:
        ops=[q for q in g.node if q.op_type=='MatMul' and q.output[0]=='logits']
        assert len(ops)==1
        left,right=ops[0].input
        keep=[x for x in g.node if x.output[0]!='logits']
        X=[p+f'row{j}.X' for j in range(8)];Y=[p+f'row{j}.Y' for j in range(8)]
        g.initializer.append(A.from_array(np.ones(8,dtype='i8'),p+'blocks'))
        keep.append(H.make_node('Split',[left,p+'blocks'],X,name=p+'cut',axis=0))
        keep.extend(H.make_node('MatMul',[X[j],right],[Y[j]],name=p+f'project{j}') for j in range(8))
        keep.append(H.make_node('Concat',Y,['logits'],axis=0,name=p+'join'))
    else:
        names={p+'cut',p+'join'}|{p+f'project{j}' for j in range(8)}
        cut={q.name:q for q in g.node if q.name in names}
        assert set(cut)==names
        left=cut[p+'cut'].input[0];right=cut[p+'project0'].input[1]
        assert all(cut[p+f'project{j}'].input[1]==right for j in range(8))
        keep=[t for t in g.node if t.name not in names]
        keep.append(H.make_node('MatMul',[left,right],['logits'],name='/lm_head/MatMul'))
    del g.node[:];g.node.extend(keep)
    o.checker.check_model(m)
    return m.SerializeToString()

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

"""Application logic assembled in report/peers.py with original model choice pins."""
PEERS={
 'smol':(7,[3318,4689,5048,743,7,2462,448,1408],[4873,4723,466,1081,7,1961,1770,262],16),
 'qwen':(1243,[1243,5072,1618,1757,3196,4571,4338,4862],[1243,3301,4313,1908,1508,3758,4877,2486],8)
}
def replay():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description='Does changing seven other requests change this answer?')
    parser.add_argument('--model',choices=['smol','qwen'],default='smol')
    parser.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'ghost-int8')
    parser.add_argument('--offline',action='store_true',help='check local files only')
    parser.add_argument('--repair',action='store_true',help='build and test the per-request version')
    parser.add_argument('--fast',action='store_true',help='per-client scales, keep the shared LM head. Use with --repair or --write-batch.')
    parser.add_argument('--check',action='store_true',help='require an observed difference and, with repair, exact restoration')
    parser.add_argument('--write-batch',type=Path,help='write new graph, fixed batch size 8, no overwrite')
    parser.add_argument('--prompt',help='replace selected text with the first 32 tokens of your own text')
    args=parser.parse_args()
    if args.fast and not (args.repair or args.write_batch):parser.error('--fast requires --repair or --write-batch')
    tag=args.model;root=args.cache
    if args.write_batch and args.write_batch.exists():raise FileExistsError(args.write_batch)
    doc,l,r,limit=PEERS[tag];j=l.index(doc)
    assert r.index(doc)==j and set(l)&set(r)=={doc}
    manifest=CATALOG[tag];files=manifest['files']
    def fetch(k):return retrieve(files[k],root/(tag+'-'+k.split('/')[-1]),args.offline)
    print(manifest['model'],rt.__version__,'CPUExecutionProvider, one thread, greedy')
    tok=Tokenizer.from_file(str(fetch('tokenizer.json')))
    cfg=json.loads(fetch('config.json').read_text())
    import pyarrow.parquet as pq
    p=retrieve(CATALOG['data'],root/'lambada.parquet',args.offline)
    data=pq.ParquetFile(p).read(columns=['text'],use_threads=False).column('text')
    prefix={i:tok.encode(data[i].as_py(),add_special_tokens=False).ids[:32] for i in set(l+r)}
    if args.prompt is not None:
        prefix[doc]=tok.encode(args.prompt,add_special_tokens=False).ids[:32]
        if len(prefix[doc])<32:parser.error('Please provide at least 32 tokens.')
    assert all(len(s)==32 for s in prefix.values())
    path=fetch('onnx/model_int8.onnx')
    print('model SHA-256 verified',files['onnx/model_int8.onnx'][-1])
    print('slot',j+1,'batches',l,r)
    base=session(str(path),True,1)
    def feed(net,indices,ix):
        row=generate(net,cfg,tok,[(i,prefix[i]) for i in indices],limit)['docs'][ix]
        assert row['document']==doc
        return row
    def text(row):return tok.decode(row['words'][:row['stop']],skip_special_tokens=True)
    ref=feed(base,[doc],0)
    print('isolated:',repr(text(ref)),flush=True)
    def test(name,model,corrected=False):
        a,b=[feed(model,z,j) for z in [l,r]]
        assert a['ids_digest']==b['ids_digest']==ref['ids_digest']
        print(name,'A:',repr(text(a)))
        print(name,'B:',repr(text(b)))
        print('same visible words',a['visible']==b['visible'],'| same complete logit and cache traces as isolated:',
              [all(y[k]==ref[k] for k in ('words','logits','kv')) for y in [a,b]],flush=True)
        if args.check:
            if corrected and args.fast:
                assert a==b,'not independent of peer group on this machine'
                print('Fast mode tests peer invariance only. No bitwise guarantee against batch size one.')
            elif corrected:assert a==b==ref,'not bit-identical on this machine'
            else:assert a['visible']!=b['visible'],'this run did not reproduce a visible difference'
    test('stock',base)
    if args.repair or args.write_batch:
        graph,meta=clients(path.read_bytes(),8)
        if args.fast:graph=cross(graph,False)
        print('per-request graph SHA-256',sha(graph),'shared MatMulInteger',meta['matmuls'],flush=True)
        if args.repair:test('local scales' if args.fast else 'repaired',session(graph,True,1),True)
        if args.write_batch:
            with args.write_batch.open('xb') as f:f.write(graph)
            print('wrote',args.write_batch)
if __name__=='__main__':replay()
