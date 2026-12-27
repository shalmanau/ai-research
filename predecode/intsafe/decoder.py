"""Fixed-state tests for a greedy, cache-aware causal LLM. No stochastic sampling.
No text, model code or prompt token IDs are written by this test.
"""
import numpy as np
from pathlib import Path
import urllib.request,json,hashlib,time,sys,gzip,gc,random,os
from intsafe.prefix import rewrite_window
from intsafe.transfer import cpu_meta
import onnxruntime as rt
def sha(data):return hashlib.sha256(data).hexdigest()
def get(item,tag,root=None):
    url,size,h=item
    if root:
        path=Path(root)/(tag+'-'+url.split('/')[-1]) if tag!='data' else Path(root).parent/'native/lambada.parquet'
        b=path.read_bytes()
    else:
        for i in range(4):
            try:
                with urllib.request.urlopen(url,timeout=140) as f:b=f.read()
                if len(b)==size and sha(b)==h:break
            except OSError:
                if i==3:raise
                time.sleep(2**i)
    if len(b)!=size or sha(b)!=h:raise RuntimeError('download check')
    return b
def inputs(tag,offset,n,root=None):
    import pyarrow as pa,pyarrow.parquet as pq
    from tokenizers import Tokenizer
    cat=json.loads(Path(__file__).with_name('decoder_files.json').read_text())
    model=cat[tag];files=model['files']
    key='onnx/model_int8.onnx'
    cfg=json.loads(get(files['config.json'],tag,root))
    tok=Tokenizer.from_str(get(files['tokenizer.json'],tag,root).decode())
    data=pq.ParquetFile(pa.BufferReader(get(cat['data'],'data',root)))
    docs=data.read(columns=['text'],use_threads=False).column('text').to_pylist()
    order=sorted(range(len(docs)),key=lambda i:sha(('CZ26/'+str(i)).encode()))
    items=[]
    for i in order:
        ids=tok.encode(docs[i],add_special_tokens=False).ids
        if len(ids)>=40:items.append((i,ids[:40]))
        if len(items)>=offset+n:break
    assert len(items)==offset+n
    return model,cfg,tok,items[offset:],get(files[key],tag,root)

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
def single(base,empty,ids):
    z,C,tpre=forward(base,empty,ids[:32],True)
    y=[int(z[-1].argmax())]
    cache=C;stakes=[];times=[]
    for k in range(8):
        u,cache,spent=forward(base,cache,[y[-1]],True)
        y.append(int(u[0].argmax()))
        stakes.append(u[0]);times.append(spent)
    return C,y,stakes,dict(prefill=tpre,reference=times,digest=state_hash(C),serial=[record(v) for v in stakes],a=y[0])

def qualify(mapping):
    a=sorted(k for k in mapping if k==mapping[k])
    b=sorted([[i,j] for i,j in mapping.items() if i<j and mapping.get(j)==i])
    return dict(fixed=a,cycles=b)
def check_two(sess,C,a,ref,candidates,repeat=False):
    rec=[];times=[];mapping={}
    for b in candidates:
        y,_,spent=forward(sess,C,[a,b])
        rec.append(dict(candidate=b,**score(y[0],ref)))
        mapping[b]=rec[-1]['token'];times.append(spent)
    result=qualify(mapping)
    repeated=None
    if repeat or len(result['fixed'])>=2 or result['cycles']:
        repeated=[record(forward(sess,C,[a,b])[0][0])['hash'] for b in candidates[::-1]]
        assert repeated==[item['hash'] for item in rec[::-1]]
    return dict(outputs=rec,seconds=times,**result,repeated=repeated)
def check_eight(sess,C,y,refs,ids):
    u,_,t=forward(sess,C,y[:8]);v,_,other=forward(sess,C,y[:1]+ids[32:39])
    trace=[score(row,ref) for row,ref in zip(u,refs)]
    return dict(oracle=trace,alternative=score(v[0],u[0]),seconds=t,alternate_seconds=other)


def run(dest,tag='smol',offset=32,n=192,prec=1,root=None,threads=1):
    if root=='AUTO':root=None
    offset,n,prec,threads=map(int,(offset,n,prec,threads))
    tic=time.monotonic();dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    def clock():return round(time.monotonic()-tic,4)
    def log(*args):print(tag,*args,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,offset,n,root)
    log('model',len(blob),'n',n)
    base=session(blob,bool(prec),threads)
    empty=blank(base,cfg)
    additional=set(tok.get_added_tokens_decoder().keys())
    stop=cfg.get('eos_token_id',[])
    additional.update(stop if isinstance(stop,list) else [stop])
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=offset,count=n,flag=bool(prec),runs=[],pilots=[],checks=[],complete=False,threads=threads,
        setup={},special=sorted(t for t in additional if t is not None))
    modes={'base':(base,base)}
    def save():
        d['seconds']=clock()
        tmp=dest.with_suffix('.partial');b=json.dumps(d,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
        tmp.write_bytes(gzip.compress(b,mtime=0));tmp.replace(dest)
    def graph(k):
        start=clock()
        code,meta=rewrite_window(blob,k or 8,k>0)
        sess=session(code,bool(prec),threads)
        d['setup'][k]=dict(**meta,hash=sha(code),seconds=clock()-start)
        log('setup',k,meta['matmuls'])
        return sess
    # Calibration is identical in each arm. Only the verification graph changes.
    modes['local']=(graph(2),graph(8))
    global_session=graph(0)
    modes['common']=(global_session,global_session)
    del global_session
    log('ready')
    for num,(i,ids) in enumerate(items):
        if num==32:
            del modes['common'];gc.collect()
        C,y,refs,rec=single(base,empty,ids)
        opt=top(refs[0]);assert opt[0]==y[1]
        rec.update(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),arms={},
                   candidates=opt,names=[tok.decode([j],skip_special_tokens=False) for j in opt])
        order=list(modes);random.Random(18924+i).shuffle(order)
        for key in order:
            two,eight=modes[key]
            rec['arms'][key]=dict(two=check_two(two,C,y[0],refs[0],opt,repeat=num<2),
                                  eight=check_eight(eight,C,y,refs,ids))
        assert state_hash(C)==rec['digest']
        d['runs'].append(rec)
        if num<3 or not (num+1)%16:
            log('row',num+1,'double/cycle/ideal reject',[(key,
                 sum(len(q['arms'][key]['two']['fixed'])>1 for q in d['runs']),
                 sum(bool(q['arms'][key]['two']['cycles']) for q in d['runs']),
                 sum([v['token'] for v in q['arms'][key]['eight']['oracle']][:7]!=[v['token'] for v in q['serial']][:7] for q in d['runs'])) for key in ('base','local')])
            save()
    # Fresh process state at the graph level. Repeat the first 12 positive pairs of each kind.
    del modes,base,two,eight
    gc.collect();new=session(blob,bool(prec),threads)
    dims=[0,0]
    for num,rec in enumerate(d['runs']):
        before=rec['arms']['base']['two']
        if len(before['fixed'])>=2 and dims[0]<12:dims[0]+=1
        elif before['cycles'] and dims[1]<12:dims[1]+=1
        else:continue
        i,ids=items[num]
        C,y,refs,r=single(new,empty,ids)
        same_r=r['digest']==rec['digest'] and r['serial']==rec['serial'] and y[0]==rec['a']
        t=check_two(new,C,y[0],refs[0],rec['candidates'][::-1],True)
        d['checks'].append(dict(row=num,document=i,serial=same_r,match=t['outputs'][::-1]==before['outputs'],data=t))
    d['complete']=True;save();log('done',len(d['checks']))
if __name__=='__main__':run(*sys.argv[1:])
