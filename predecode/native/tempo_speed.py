"""Suffix generation speed including reusing the same prefix at different budgets."""
from tempo import *
from infer import Runtime
import time,hashlib,csv,json
from pathlib import Path
import numpy as np
def now(dev):
    if 'cuda' in str(dev):t.cuda.synchronize(dev)
    return time.perf_counter_ns()
def digest(x):
    return hashlib.sha256(x.cpu().numpy().astype('<i8').tobytes()).hexdigest()
def save(p,rows):
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@t.inference_mode()
def bench(m,u,clock,steps,reps=9,warmups=2,seed=57626,light=False):
    B,N=u.shape;N-=1
    regimes=[(10,10,None,'repeat','active'),(8,8,clock,'repeat','active'),(8,10,clock,'repeat','active')]
    if not light:
        regimes.extend([(8,10,clock,'repeat','old'),(8,10,None,'repeat','active'),(8,10,clock,'end','active'),
          (6,10,clock,'repeat','active'),(10,8,clock,'end','active'),(8,8,None,'repeat','active')])
    methods={}
    for p,k,slot,rule,flag in regimes:
        tag='bare' if slot is None else flag
        c=Context(m,B,N,p,slot)
        methods[f'{p}-{k}-{rule}-{tag}']=(c,c.fork(steps,k,rule,p if flag=='old' else 'active'))
    for depth,cue in [(10,'normal'),(8,'lead')]:
        methods[f'original-{depth}']=(None,Runtime(m,k=depth,cue=cue).allocate(B,N+steps))
    rng=np.random.default_rng(seed)
    for rep in range(-warmups,reps):
        order=list(methods)
        rng.shuffle(order)
        for tag in order:
            c,r=methods[tag]
            if c is None:
                r.rewind()
                t0=now(m.dev)
                # Same division between prefix and final known token as in the alternative.
                r.consume(u[:,:N])
                t1=now(m.dev)
                ids=u[:,N:];seq=[]
                for _ in range(steps):
                    ids=r.step(ids)
                    seq.append(ids)
                out=t.cat(seq,dim=1);calls=r.k*N+((m.L-r.k) if r.cue=='lead' else 0)
                shared=0
            else:
                t0=now(m.dev)
                c.prefill(u[:,:N])
                t1=now(m.dev)
                out=r.generate(u[:,N:],steps);calls=c.depth*N
                shared=0 if c.clock is None else sum(size(w) for r0 in c.clock for layer in r0 for w in layer)
            t2=now(m.dev)
            if rep<0:continue
            yield dict(name=tag,batch=B,prefix=N,queries=steps,k=r.k,rep=rep,kv_bytes=r.cache_bytes(),constant_bytes=shared,
                   prefix_calls=calls,query_calls=r.k*steps,
                   prefill_ms=(t1-t0)*1.e-6,decode_ms=(t2-t1)*1.e-6,ms_per_step=(t2-t1)*1.e-6/steps,
                   total_ms=(t2-t0)*1.e-6,tokens_per_second=steps*B*1.e9/(t2-t1),digest=digest(out))
@t.inference_mode()
def profile(m,out,light=False):
    out=Path(out)
    device=m.dev
    rows=[]
    for j in range(2 if light else 8):
        t0=now(device)
        slots=build_slots(m)
        sec=now(device)-t0
        rows.append(dict(rep=j,elapsed_ms=1.e-6*sec))
    save(out/'slot-cost.csv',rows)
    sequence=(np.arange(23,dtype='int64')[None] if light else tokens(m,'validation',1,1537))
    records=[]
    for n in ([10] if light else [128,512,1536]):
        u=t.as_tensor(sequence[:,:n+1],device=device)
        for row in bench(m,u,slots['foreign'],2 if light else 24,1 if light else 9,0 if light else 2,light=light):
            records.append(row)
        save(out/'query-speed.csv',records)
        print('measured prefix',n,len(records),flush=True)
    (out/'run.json').write_text(json.dumps(dict(torch=str(t.__version__),model=m.tag,device=str(device),
                  hardware=t.cuda.get_device_name(device) if 'cuda' in device else 'cpu',dtype=str(m.dtype),python=sys.version)))
def main(out,dev):
    if 'cuda' in dev:t.cuda.set_device(dev)
    profile(Llama(dev),out)
if __name__=='__main__':
    from test_cache import tiny
    import tempfile
    t.manual_seed(139);t.set_num_threads(1)
    with tempfile.TemporaryDirectory() as out:profile(tiny(),out,True)
