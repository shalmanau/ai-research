"""Portable development evaluation and agreement against the PyTorch training code."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'anchors'))
from consensus import features,get,blind,assess
import numpy as np,time,csv
import numpy_net as nx
def val(l,n,idx=0):
    a,x=get('validation',l,n,idx)
    b,y=get('validation','en',n,idx)
    p=np.random.default_rng(625813+sum(map(ord,l))+idx).permutation(n)
    q=np.random.default_rng(625813+sum(map(ord,'en'))+idx).permutation(n)
    A,s=features([x[k] for k in p]);B,r=features([y[k] for k in q])
    return (A,B,s,r),(a[p],b[q])
def convert(fn):
    import torch as t
    t.set_num_threads(1)
    from recur import Exchange
    ck=t.load(fn,weights_only=True,map_location='cpu')
    nt=Exchange(ck['width'])
    nt.load_state_dict(ck['state']);nt.eval()
    state={k:v.detach().numpy() for k,v in nt.state_dict().items()}
    np.savez(Path(fn).with_suffix('.npz'),**state)
    z,_=val('de',96)
    a=list(nx.run(state,*z,it=6))
    with t.no_grad():
        b=nt(*[t.as_tensor(d[None],dtype=t.float32) for d in z],steps=6,history=True)
    print('agreement',fn,[(i,float(abs(x-y.numpy()[0]).max())) for i,(x,y) in enumerate(zip(a,b))],flush=True)
def run(fn,langs=('ru','zh-CN','de','ar','es','ja','pl','ko'),n=512):
    start=time.monotonic()
    if fn.endswith('.pt'):convert(fn)
    nt=dict(np.load(Path(fn).with_suffix('.npz')))
    rec=[]
    for l in langs:
        z,k=val(l,n)
        p=blind(*z)
        rows=list(nx.run(nt,*z,it=16))
        ans={f'iter{i}':assess(rows[i],*k) for i in [0,1,2,4,8,12,16]}
        ans['fixed']=assess(p,*k)
        rec.append(dict(lang=l,n=n,**ans))
        print(l,{a:round(b,1) for a,b in ans.items()},round(time.monotonic()-start,1),flush=True)
    loc=Path(fn)
    with open(f'results/hval{loc.parent.name}_{loc.stem}_{n}.csv','w') as f:
        csvw=csv.DictWriter(f,fieldnames=rec[0].keys());csvw.writeheader();csvw.writerows(rec)
if __name__=='__main__': run(sys.argv[1],*([sys.argv[2].split(',')] if len(sys.argv)>2 else []))
