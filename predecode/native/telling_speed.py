"""Cache and runtime comparison with the actual modified BF16 parameter in use."""
from telling import *
from texts import tokens
def arms(m,table):
    return {'native':(Runtime(m),None),'raw9':(Runtime(m,k=9),None),'raw8':(Runtime(m,k=8),None),
            'az8':(Runtime(m,k=8),-24.),'feedback8':(Runtime(m,k=8),-19.375),
            'lead8':(Runtime(m,k=8,cue='lead'),None),'calibrated':(Runtime(m,table),None)}
@t.inference_mode()
def measure_speed(m,prompt,table,extra=16,reps=9,seed=904374):
    B,T=prompt.shape
    variants=arms(m,table);rng=np.random.default_rng(seed)
    for variant,w in variants.values():variant.allocate(B,T+extra)
    saved={};times=[]
    for i in range(-2,reps):
        order=list(variants);rng.shuffle(order)
        for j,key in enumerate(order):
            task,w=variants[key]
            task.rewind()
            with value(m,w):
                t0=stamp(m)
                x=task.step(prompt);sequence=[x]
                t1=stamp(m)
                for _ in range(extra):
                    x=task.step(x);sequence.append(x)
                t2=stamp(m)
            assert task.p==T+extra
            answer=t.cat(sequence,1).cpu().numpy()
            checksum=dsha(answer)
            if key not in saved:saved[key]=checksum
            assert checksum==saved[key]
            if i>=0:
                times.append(dict(method=key,rep=i,order=j,prefix=T,extra=extra,batch=B,k=task.k,cache_bytes=task.cache_bytes(),
                  prompt_ms=(t1-t0)*1.e-6,roll_ms=(t2-t1)*1.e-6,end_ms=(t2-t0)*1.e-6,
                  token_ms=(t2-t1)*1.e-6/extra,sequences=saved[key],device=str(m.dev),torch=str(t.__version__),threads=t.get_num_threads(),
                  dtype=str(m.dtype),device_name=t.cuda.get_device_name(m.dev) if 'cuda' in str(m.dev) else 'cpu'))
        print('benchmark',B,T,i,round(time.perf_counter(),2),flush=True)
    return times
def benchmark(dest,dev):
    m=Llama(dev);table=fromfile('signals/noise24.npz')
    out=[]
    for B,T in [(1,96),(4,96)]:
        u=t.as_tensor(tokens(m,'validation',B,T,offset=13572),device=dev)
        times=measure_speed(m,u,table)
        out+=times
        with open(dest/'speed.csv','w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':
    from test_cache import tiny
    t.set_num_threads(1);t.manual_seed(14128)
    rows=measure_speed(tiny(),t.randint(103,(3,10)),np.ones((8,4,2)),extra=3,reps=2)
    assert len(rows)==14
    print(rows[0])
