"""One independent wordpiece seed per variant. Pre-tokenize once and checksum."""
import sys
import runs.shift as exp
from pathlib import Path
import numpy as np,torch as t,json,time,hashlib
t.set_num_threads(1)
def inputs():
    tok=exp.Tokenizer.from_file('data/ring-tokenizer.json')
    corpus={}
    for s in ('train','validation','test','news'):
        fn=Path('cache')/('ids-'+s+'.npy')
        if not fn.exists():
            text=exp.get(s)
            arr=np.array([i for enc in tok.encode_batch(text) for i in enc.ids],dtype=np.int64)
            np.save(fn,arr)
        z=np.load(fn)
        print(s,len(z),hashlib.sha256(z.tobytes()).hexdigest(),flush=True)
        corpus[s]=t.from_numpy(z)
    return corpus
def cfg():
    return dict(N=66,D=96,H=4,L=4,B=32,V=4096,steps=1200,eval=96,evalbatch=48,rate=.0025)
if __name__=='__main__':
    data=inputs()
    exp.out=Path('data/wordlocal');exp.out.mkdir(parents=True,exist_ok=True)
    for job in sys.argv[1:]:
        seed=177
        if not (exp.out/f'{job}-{seed}.json').exists():
            exp.train(job,data,'cpu',cfg(),seed)
