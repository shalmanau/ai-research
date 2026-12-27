"""Live, single-chain verification on unseen CanItEdit prompts. All code is inert."""
from pathlib import Path
import os,json,struct,time,ctypes as ct,sys,platform,subprocess,random
import pyarrow.parquet as pq
import numpy as np
from tokenizers import Tokenizer
from guard.runlive import fetch_model,MODELS,Engine,t,sha
from guard.edit_inputs import tokfile,receive,dev,rows,group,ROOT,SOURCES
from guard.shifted import prefix_costs
TAGU=('Qwen/Qwen2.5-Coder-1.5B-Instruct','2e1fd397ee46e1388853d2af2c993145b0f1098a','c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8')
DEVHASH={'cie':'24c9f993cd8da70d43e150e832add7ee8aa6b75694f490f0db20af564ae17d79',
         'hef':'aca52eaad6268b3b5a8403862ed6127241bbc2900100113068e35a008935eb37'}
ARMS=('first','last','first8','free_backoff','free_learn2','paid_learn2','strict','single')
WIDTH=16
KEY=31327109

def samples(tokenizer,limit):
    records=pq.read_table(receive('orig'),columns=['id','before','instruction_descriptive'],use_threads=False).to_pylist()
    training=dev('cie',{a['id'] for a in records})
    inputs=[];warm=None;oversize=[]
    fence=chr(96)*3
    for a in sorted(records,key=lambda item:sha("CR-live/"+str(item['id']))):
        before=a['before']
        body=('Edit this Python program according to the instruction. Return the entire updated program. '
              'Do not include explanations.\n\n'+a['instruction_descriptive']+'\n\n'+fence+'python\n'+before+'\n'+fence)
        p='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n'+fence+'python\n'
        tokenize=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
        x=tokenize(before);prompt=tokenize(p)
        item=(a['id'],sha(p),x,prompt)
        if a['id'] in training:
            if len(prompt)<500 and warm is None:warm=item
            continue
        if len(prompt)>1200:oversize.append(a['id']);continue
        if len(inputs)<limit:inputs.append(item)
    assert warm is not None and inputs
    return warm,inputs,oversize

def prepare():
    ROOT.mkdir(exist_ok=True,parents=True)
    for name,sig in DEVHASH.items():
        dest=ROOT/(name+'-dev.bin')
        if not dest.is_file():
            tok=tokfile()
            train=dev(name,{group(r['metadata']) for _,r in rows(name)})
            with dest.open('wb') as f:
                for i,r in rows(name):
                    if group(r['metadata']) not in train or not r['prediction']:continue
                    x,y=[tok.encode(r[k],add_special_tokens=False).ids for k in ('source','prediction')]
                    f.write(struct.pack('<IIIQ',int(name=='hef'),len(x),len(y),i))
                    f.write(np.asarray(x+y,dtype='<u4').tobytes())
        assert sha(dest.read_bytes())==sig,(name,sha(dest.read_bytes()))
    dest=ROOT/'advisor.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-shared','-fPIC',str(Path(__file__).with_name('edit_live.cpp')),'-o',str(dest)],check=True)
    return dest

I=ct.c_int;P=ct.c_void_p
def array(words):return (I*len(words))(*words)
class Advisor:
    def __init__(self,path):
        self.c=c=ct.CDLL(str(path.resolve()))
        for func,inp,out in (
            (c.readbook,[ct.c_char_p],P),(c.releasebook,[P],None),(c.begin_session,[I,P,P,I],P),
            (c.propose,[P,P,I],I),(c.commit_words,[P,P,I,I],None),(c.finish,[P],I)):
            func.argtypes=inp;func.restype=out
        self.book=c.readbook(os.fsencode(ROOT))
        assert self.book
    def close(self):self.c.releasebook(self.book)
    def start(self,a,x):return self.c.begin_session(ARMS.index(a),self.book,array(x),len(x))
    def propose(self,h,k):
        buf=(I*k)()
        n=self.c.propose(h,buf,k)
        assert 0<=n<=k
        return buf[:n]
    def observe(self,h,block,short):
        self.c.commit_words(h,array(block),len(block),int(short))

def decode(model,adv,a,p,x,L):
    now=time.perf_counter;start=now()
    h=adv.start(a,x) if a!='single' else None
    y=[];ends=[];proposed=0;run=0.
    while len(y)<L:
        guess=adv.propose(h,min(WIDTH,L-len(y)-1)) if h else []
        proposed+=len(guess)
        z=now()
        typed=model.predict([y[-1] if y else p[-1]]+guess,len(p)-1+len(y))
        run+=now()-z
        block=[]
        for i,v in enumerate(typed):
            block.append(v)
            if i>=len(guess) or v!=guess[i] or v in model.eos:break
        y.extend(block);ends.append(len(y))
        done=y[-1] in model.eos or len(y)>=L
        if h:adv.observe(h,block,len(block)<=WIDTH and not done)
        if done:break
    forced=adv.c.finish(h) if h else 0
    elapsed=now()-start
    assert len(y)<=L
    return dict(mode=a,calls=len(ends),tokens=len(y),nodes=proposed,positions=proposed+len(ends),
                seconds=elapsed,overhead=elapsed-run,forced=forced,ends=ends,ended=y[-1] in model.eos,
                sha=sha(np.asarray(y,dtype='<i4').tobytes())),y

def audit(x,row,y):
    # Check every prefix, regardless of agreement with the single-token control.
    d=prefix_costs(x,y)
    calls=np.searchsorted(row['ends'],np.arange(1,len(y)+1))+1
    cap=(100*np.arange(1,len(y)+1)+529*WIDTH*np.array(d[1:])+100*WIDTH+99)//(100*(1+WIDTH))
    row['edits']=d[-1];row['cap']=int(cap[-1]);row['max_gap']=int((calls-cap).max())
    if row['mode'] in ('paid_learn2','strict'):assert row['max_gap']<=0

@t.inference_mode()
def live(device='cpu',tag='c',size=40,L=192,duration=9500,threads=2,cache_load=None,outdir=None):
    if tag=='u':MODELS['u']=TAGU
    start=time.monotonic()
    t.set_num_threads(threads)
    if device=='cuda':t.backends.cuda.matmul.allow_tf32=False
    root=Path(cache_load) if cache_load else Path(os.environ.get('BY_DATA','cache'))
    dest=Path(outdir or '.')/('cq-hardware-'+device+'.json')
    modeldir=fetch_model(tag,root)
    tok=Tokenizer.from_file(str(modeldir/'tokenizer.json'));tok.no_truncation();tok.no_padding()
    first,items,oversize=samples(tok,size)
    print(tag,device,'valid',len(items),'oversize',len(oversize),flush=True)
    tic=time.monotonic()
    adv=Advisor(prepare())
    setup=time.monotonic()-tic
    print('advisor ready',round(setup,1),flush=True)
    model=Engine(modeldir,cap=1472,device=device)
    info=dict(model=MODELS[tag],width=WIDTH,arms=ARMS,key=KEY,limit=L,n=size,duration=duration,
              hashes=DEVHASH,origin=SOURCES['orig'],setup=setup,threads=t.get_num_threads(),
              torch=str(t.__version__),numpy=str(np.__version__),platform=platform.platform(),cpu=platform.processor(),
              device=device,name=t.cuda.get_device_name(0) if device=='cuda' else platform.processor(),
              selected=[a[0] for a in items],oversize=oversize,tokenizer=sha((modeldir/'tokenizer.json').read_bytes()))
    _,_,x,p=first
    model.prompt(p)
    for a in ARMS:
        row,y=decode(model,adv,a,p,x,min(32,L));audit(x,row,y)
    result=[];rng=random.Random(KEY);t0=time.monotonic()
    sync=t.cuda.synchronize if device=='cuda' else (lambda:None)
    for i,(ident,sig,x,p) in enumerate(items):
        if i and time.monotonic()-start+(time.monotonic()-t0)/i>duration:break
        order=list(ARMS);rng.shuffle(order)
        tic=time.perf_counter();model.prompt(p);sync();prefill=time.perf_counter()-tic
        group=[]
        for a in order:
            row,y=decode(model,adv,a,p,x,L)
            audit(x,row,y)
            group.append(row)
        keys=len({r['sha'] for r in group})
        result.append(dict(task=ident,prompt=sig,source=len(x),p=len(p),prefill=prefill,distinct=keys,rows=group))
        info['elapsed']=time.monotonic()-start
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(metadata=info,groups=result),separators=(',',':')))
        tmp.replace(dest)
        print('task',i+1,ident,len(x),len(p),len(y),keys,[(r['mode'],r['calls'],round(r['seconds'],2)) for r in group],round(info['elapsed'],2),flush=True)
    adv.close()
    print('done',len(result),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':live()
