"""Live Gumbel sampling using an actual attention tree and a small fixed n-gram index."""
from pathlib import Path
import time,os,gc,sys,json,hashlib,random,subprocess,collections
import numpy as np
from guard.runlive import SETS,MODELS,fetch_model,inputs,sha,checksum,pack,data,Tokenizer
from guard.tree_engine import TreeEngine,Layout,t
from guard.seeded import Table,plan,MODES
HIST='8f2fdf3f3e938e12fd932743a33b2e68fa19186769f33bcc367a5b6ca5e84565'
TEMP=.8

def get_hist(root):
    root=Path(root);file=root/'hist.bin'
    if not file.exists():
        if not (root/'bank.bin').exists():data.download('bank');pack(['bank'])
        assert checksum(root/'bank.bin')=='dcf98904f73491babce99a32e5678251c106bb685ee4a1d4c7197ac703d61762'
        src=Path(__file__).parent
        subprocess.run(['g++','-std=c++17','-O3',str(src/'histbank.cpp'),'-o',str(root/'makehist')],check=True)
        subprocess.run([str(root/'makehist'),str(root/'bank.bin'),str(file)],check=True)
    assert checksum(file)==HIST
    return Table(file)

def matrix(seed,n,d):
    # The sample is indexed by the output position. The path used to reveal it
    # never enters the seed, even when the draft wastes or skips branches.
    code=int(sha('CM-v1/'+seed)[:32],16)
    rng=np.random.Generator(np.random.PCG64(code))
    t0=rng.standard_exponential((n,d),dtype=np.float32)
    np.maximum(t0,np.finfo(np.float32).tiny,out=t0);np.log(t0,out=t0)
    return -t0
def sync(device):
    if str(device).startswith('cuda'):t.cuda.synchronize()
class Sampled(TreeEngine):
    def init(self,limit):
        self.shared=t.zeros(limit+1,self.U.shape[0],device=self.device,dtype=t.float32)
        self.origin=t.zeros((),device=self.device,dtype=t.long)
        self.graphs={}
    def sample(self,z):
        raw=self.multi(z)
        indices=z[:,1]+(z[0,-1]-self.origin)
        g=self.shared.index_select(0,indices)
        return t.add(g,raw,alpha=1/TEMP).argmax(-1)
    def capture(self,sizes):
        if not str(self.device).startswith('cuda'):return
        for n in sorted(set(sizes)):
            z=Layout(1,{},0,n).inputs.to(self.device)
            s=t.cuda.Stream()
            s.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(s):
                for _ in range(3):self.sample(z)
            t.cuda.current_stream().wait_stream(s);t.cuda.synchronize()
            g=t.cuda.CUDAGraph()
            with t.cuda.graph(g):values=self.sample(z)
            self.graphs[n]=(g,z,values)
        t.cuda.synchronize()
    def step_random(self,layout,left):
        assert layout.front>=0 and layout.front+layout.rows<=self.cap and left>0
        if layout.rows in self.graphs:
            g,z,answer=self.graphs[layout.rows]
            z.copy_(layout.inputs)
            g.replay()
        else:answer=self.sample(layout.inputs.to(self.device))
        words,take=layout.finish(answer.tolist(),left,self.eos)
        self.compact(layout.front,take)
        return words

def seq_hash(z):return sha(np.asarray(z,dtype='<i4').tobytes())
def generate(model,p,index,mode,limit,seed):
    # The caller has already run prefill on p[:-1]. Each mode starts at p[-1].
    clk=time.perf_counter;sync(model.device);st=clk()
    noise=matrix(seed,limit+4,model.U.shape[0])
    model.shared[:limit].copy_(t.from_numpy(noise[:limit]));model.origin.fill_(len(p)-1)
    sync(model.device);prep=clk()-st
    net=0;plans=0;slots=0;max_slots=0;ends=[];words=p[:]
    while len(words)<len(p)+limit:
        pos=len(words)-len(p)
        left=limit-pos
        start=clk()
        candidates=plan(mode,index,words,noise[pos:],left,model.eos)
        layout=Layout(words[-1],candidates,len(words)-1)
        slots+=layout.n-1;max_slots=max(max_slots,layout.n-1)
        plans+=clk()-start
        start=clk()
        z=model.step_random(layout,left)
        words.extend(z);ends.append(len(words)-len(p))
        net+=clk()-start
        if z[-1] in model.eos:break
    sync(model.device);elapsed=clk()-st
    out=words[len(p):]
    return dict(mode=mode,tokens=len(out),calls=len(ends),positions=slots+len(ends),nodes=slots,
          maximum=max_slots,seconds=elapsed,preparation=prep,planning=plans,execution=net,
          ended=out[-1] in model.eos,sha=seq_hash(out),ends=ends),out

def vanilla(model,p,limit,seed):
    # Independent serial attention, no speculative tree in this test.
    noise=matrix(seed,limit+4,model.U.shape[0]);y=[]
    for i in range(limit):
        v=model.forward(t.tensor([y[-1] if y else p[-1]],dtype=t.long,device=model.device),len(p)-1+i)
        g=t.from_numpy(noise[i]).to(model.device)
        token=int(t.add(g,v[0],alpha=1/TEMP).argmax())
        y.append(token)
        if token in model.eos:break
    return y
def joint_timeline(a,b):
    # Positive if the first response is behind on any prefix.
    z=np.arange(1,min(a[-1],b[-1])+1)
    return int(np.max(np.searchsorted(a,z)-np.searchsorted(b,z)))
def compare(rows,outputs):
    base=outputs['single']
    for m,r in rows.items():
        w=outputs[m]
        r['common']=next((i for i,(a,b) in enumerate(zip(base,w)) if a!=b),min(len(base),len(w)))
        r['same']=int(base==w)
        r['larger_lag']=None
    for a,b in [('fixed8','fixed4'),('shared8','shared4'),('shared4','trim'),('plain4','plain_trim')]:
        if a in rows and b in rows and outputs[a]==outputs[b]:
            gap=joint_timeline(rows[a]['ends'],rows[b]['ends'])
            rows[a]['larger_lag']=gap
            assert gap<=0,(a,b,gap)
    return sum(v['same'] for v in rows.values())
def dump(file,doc):
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(doc,ensure_ascii=True,separators=(',',':'),sort_keys=True,allow_nan=False))
    temp.replace(file)



@t.inference_mode()
def live(device,n,seconds,tag='q',limit=80,threads=2,offset=52,smoke=False):
    begin=time.monotonic();t.set_num_threads(threads)
    assert device in ('cpu','cuda')
    t.backends.cuda.matmul.allow_tf32=False
    def elapsed():return round(time.monotonic()-begin,3)
    root=data.CACHE;root.mkdir(exist_ok=True,parents=True)
    file=Path.cwd()/('cm-hardware-'+device+'-'+tag+'.json')
    modeldir=fetch_model(tag,root)
    tok=Tokenizer.from_file(str(modeldir/'tokenizer.json'))
    allrows={};hashes={}
    for task in SETS:
        allrows[task],hashes[task]=inputs(root,tok,task,n+2,offset-2)
    info=dict(model=MODELS[tag],n=n,offset=offset,limit=limit,threads=threads,mode=MODES,
             torch=str(t.__version__),numpy=str(np.__version__),device=device,temperature=TEMP,
             gpu=t.cuda.get_device_name(0) if device=='cuda' else '',
             prompt_sets=hashes,table=HIST,time_limit=seconds,precision='float32')
    t0=time.monotonic();index=get_hist(root)
    info['table_entries']=index.count;info['table_seconds']=time.monotonic()-t0
    gc.collect()
    print('table',len(index.index),index.count,elapsed(),flush=True)
    model=Sampled(modeldir,cap=448,device=device)
    model.init(limit)
    print('model',tag,'width',model.width,'threads',t.get_num_threads(),elapsed(),flush=True)
    try:model.capture(range(1,10))
    except RuntimeError as err:
        print('CUDA capture unavailable',type(err).__name__,flush=True)
        model.graphs={}
    info['graphs']=sorted(model.graphs)
    # Compare every path with serial attention on a separate prompt.
    # No test responses or labels are used for tuning.
    def run(task,i,order,active,check):
        number,digest,p=allrows[task][i]
        seed=f'{tag}/{task}/{number}/{digest}'
        sync(device);start=time.perf_counter();model.prompt(p);sync(device)
        prefill=time.perf_counter()-start
        rows={};outs={}
        if check:
            cache=model.cache[:,:,:,:len(p)-1,:].clone()
            serial=vanilla(model,p,active,seed)
        for arm in order:
            rows[arm],outs[arm]=generate(model,p,index,arm,active,seed)
        same=compare(rows,outs)
        if 'margin4' in outs:
            from guard.price import certificate
            noise=matrix(seed,active+4,model.U.shape[0])
            r=rows['margin4']
            r['certificate']=certificate(index,p,outs['margin4'],noise,r['ends'])
        if check:
            assert t.equal(cache,model.cache[:,:,:,:len(p)-1,:])
            print('audit',task,number,same,len(order),'same as vanilla',serial==outs['single'],elapsed(),flush=True)
        else:
            print('trial',task,i-2,number,same,'calls',[rows[m]['calls'] for m in MODES],elapsed(),flush=True)
        return dict(task=task,index=number,sha=digest,plen=len(p),trial=i-2,order=list(order),
                 vanilla=seq_hash(serial) if check else None,modes=rows,prefill=prefill)
    warm=[run('arc',0,list(MODES),min(10,limit),True),
          run('mbpp',1,list(MODES)[::-1],min(16,limit),True)]
    result=dict(meta=info,warm=warm,trials=[],complete=False);dump(file,result)
    if smoke:return result
    rng=random.Random(632053)
    primary=list(MODES);rng.shuffle(primary)
    for i in range(n):
        tasks=list(SETS);rng.shuffle(tasks)
        if i and elapsed()+1.15*(elapsed()-info['table_seconds'])/i>seconds:break
        for task in tasks:
            step=len(result['trials'])
            k=step%len(primary)
            if k==0 and step and not (step//len(primary))%2:rng.shuffle(primary)
            order=primary[k:]+primary[:k]
            if (step//len(primary))%2:order=order[::-1]
            trial=run(task,i+2,order,limit,False)
            result['trials'].append(trial)
        result['complete']=i+1==n
        dump(file,result)
    result['elapsed']=elapsed();dump(file,result)
    return result
