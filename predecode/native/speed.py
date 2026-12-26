"""Measure end-to-end greedy decoding, including the complete vocabulary projection at each step."""
from test_cache import verify,candidates
from infer import *
from llama import Llama,tokens
import time,hashlib,csv,sys
def flush(m):
    if str(m.dev).startswith('cuda'):t.cuda.synchronize(m.dev)
def monitor(m):
    flush(m)
    return time.perf_counter_ns()
@t.inference_mode()
def measure(m,u,decode,table,reps=9,seed=8352):
    B,T=u.shape
    runtimes=candidates(m,table)
    # Allocate once for every variant. No allocation, disk or tokenizer cost in the measured interval.
    for q in runtimes.values():q.allocate(B,T+decode)
    rng=np.random.default_rng(seed)
    for it in range(-2,reps):
        order=list(runtimes);rng.shuffle(order)
        for key in order:
            q=runtimes[key];q.rewind()
            t0=monitor(m)
            h=q.step(u)
            t1=monitor(m)
            steps=[h]
            for i in range(decode):
                h=q.step(h)
                steps.append(h)
            t2=monitor(m)
            pred=t.cat(steps,dim=1).cpu().numpy()
            if it<0:continue
            yield dict(name=key,batch=B,prefix=T,extra=decode,k=q.k,rep=it,kv_bytes=q.cache_bytes(),
                  prefill_ms=(t1-t0)*1.e-6,decode_ms=(t2-t1)*1.e-6,ms_per_step=(t2-t1)*1.e-6/decode,
                  end_to_end_ms=(t2-t0)*1.e-6,tokens_per_second=decode*B*1.e9/(t2-t1),
                  digest=hashlib.sha256(pred.tobytes()).hexdigest())
@t.inference_mode()
def main(dest,file,device,light=False):
    if 'cuda' in device:t.cuda.set_device(device)
    m=Llama(device)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    table=fromfile(file)
    u=t.as_tensor(tokens(m,'validation',1,21),dtype=t.long,device=device)
    name=t.cuda.get_device_name(device) if 'cuda' in device else 'cpu'
    print('system',t.__version__,name,t.get_num_threads(),m.dtype,flush=True)
    verify(m,u,table,light=True)
    print('runtime matches independent recurrence',flush=True)
    seen=[]
    for b,T,n in ([(1,12,2)] if light else [(1,128,24),(1,512,24),(8,128,24),(8,512,24)]):
        u=t.as_tensor(tokens(m,'validation',b,T),dtype=t.long,device=device)
        rows=list(measure(m,u,n,table,reps=1 if light else 9))
        seen.extend([dict(device=name,torch=str(t.__version__),dtype=str(m.dtype),**r) for r in rows])
        with open(dest/'greedy.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=seen[0]);w.writeheader();w.writerows(seen)
        print('speed',b,T,n,[(q,round(float(np.median([r['ms_per_step'] for r in rows if r['name']==q])),4))
                        for q in sorted(set(r['name'] for r in rows))],flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    main('reports/native/speed','reports/native/schedule/8-noise-separate-24.npz',sys.argv[1] if len(sys.argv)>1 else 'cpu',True)
