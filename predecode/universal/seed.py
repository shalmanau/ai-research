"""Ablate learned initialization and learned vs analytic feedback."""
from eval_numpy import *
from blind import align,graph_seed,sink
from graph import calc,distance
def prior(state,z):
    g,h,a,b=z
    x,A=nx.prepare(g,a);y,B=nx.prepare(h,b)
    v=nx.prior(x,y)
    return nx.cent(nx.ff(v,state,'seed')+state['temp'][0]*(.45*v[:,:,0]+.5*v[:,:,4]+.3*v[:,:,10]+.5*v[:,:,13]))
def resolve(state,z):
    g,h,a,b=z
    s=prior(state,z)
    q=graph_seed(*z)
    return {'hand':q,'network':distance(s),'fused':distance(distance(s)+q)}
def calc_traces(state,z,key):
    vals={}
    for name,p in resolve(state,z).items():
        tr=[]
        p=p.astype('f')
        calc(p,z[0],z[1],nit=24,pre=True,power=.75,prior=.5,temp=4,trace=tr)
        vals[name]=[assess(sink(p),*key)]+[assess(tr[i-1],*key) for i in [1,4,8,16,24]]
    return vals
def run_trials(fn,langs=('ru','de','ar','zh-CN','ja','ko','es','pl'),n=512):
    now=time.monotonic()
    nt=dict(np.load(Path(fn).with_suffix('.npz')))
    rec=[]
    for l in langs:
        z,k=val(l,n)
        vals=calc_traces(nt,z,k)
        for scheme,v in vals.items():
            rec.append(dict(lang=l,n=n,scheme=scheme,**{f'iter{i}':d for i,d in zip([0,1,4,8,16,24],v)}))
        print(l,{a:np.round(b,1).tolist() for a,b in vals.items()},round(time.monotonic()-now,2),flush=True)
        loc=Path(fn)
        with open(f'results/start{loc.parent.name}_{loc.stem}_{n}.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rec[0].keys());w.writeheader();w.writerows(rec)
if __name__=='__main__':run_trials(sys.argv[1])
