"""Only here are real corpora introduced into the artificial matrix experiment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'anchors'))
from consensus import features,get,blind,assess
import numpy as np,time,csv
from recur import *
t.set_num_threads(1)
def load(fn):
    ck=t.load(fn,weights_only=True,map_location='cpu')
    nt=Exchange(ck['width'])
    nt.load_state_dict(ck['state'])
    return nt.eval()
def val(l,n,idx=0):
    a,x=get('validation',l,n,idx)
    b,y=get('validation','en',n,idx)
    p=np.random.default_rng(625813+sum(map(ord,l))+idx).permutation(n)
    q=np.random.default_rng(625813+sum(map(ord,'en'))+idx).permutation(n)
    A,s=features([x[k] for k in p]);B,r=features([y[k] for k in q])
    return (A,B,s,r),(a[p],b[q])
def tab(z):
    return [t.as_tensor(d[None],dtype=t.float32) for d in z]
@t.no_grad()
def run(fn,langs=('ru','zh-CN','de','ar','es','ja','pl','ko'),n=512):
    start=time.monotonic()
    nt=load(fn)
    rec=[]
    for l in langs:
        z,k=val(l,n)
        p=blind(*z)
        rows=nt(*tab(z),steps=18,history=True)
        ans={f'iter{i}':assess(rows[i][0].numpy(),*k) for i in [0,1,2,4,8,12,18]}
        ans['fixed']=assess(p,*k)
        rec.append(dict(lang=l,n=n,**ans))
        print(l,{a:round(b,1) for a,b in ans.items()},round(time.monotonic()-start,1),flush=True)
    loc=Path(fn)
    with open(f'results/hval{loc.parent.name}_{loc.stem}_{n}.csv','w') as f:
        csvw=csv.DictWriter(f,fieldnames=rec[0].keys());csvw.writeheader();csvw.writerows(rec)
if __name__=='__main__': run(sys.argv[1],*([sys.argv[2].split(',')] if len(sys.argv)>2 else []))
