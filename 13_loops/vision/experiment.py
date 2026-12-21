"""Interventions in a recurrent classifier. Run on a single CPU thread."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).resolve().parent
SEEDS=range(60,70)
MODELS={'shared':(64,True),'separate':(64,False),'compact':(37,False)}
EXTRA={'early':'dxx','center':'xdx','late':'xxd','one_early':'d00',
       'one_center':'0d0','one_late':'00d'}
ROUTES={'off':'000','first':'x00','middle':'0x0','last':'00x',
        'original':'xxx','donor':'ddd'}
CUTS=['clean','half','full','same','noise']

def data():
    file=ROOT.parents[1]/'12_transplant'/'mnist_14.npz'
    with np.load(file) as z:
        a=[(torch.tensor(z[s+'_sum'],dtype=torch.float32)/1020,
            torch.tensor(z[s+'_label'],dtype=torch.long)) for s in ['train','test']]
    assert a[0][0].shape==(60000,196) and a[1][0].shape==(10000,196)
    return a

def pairs(y):
    g=np.random.default_rng(132671)
    a=y.numpy()
    # Make the donor sequence a permutation without equal-class matches.
    other=g.permutation(len(y))
    for i in np.flatnonzero(a[other]==a):
        if a[other[i]]!=a[i]:
            continue
        j=g.choice(np.flatnonzero((a[other]!=a[i]) & (a!=a[i])))
        other[i],other[j]=other[j],other[i]
    same=np.empty_like(a)
    for k in range(10):
        ix=g.permutation(np.flatnonzero(a==k))
        same[ix]=np.roll(ix,1)
    assert np.unique(other).size==np.unique(same).size==len(a)
    assert (a!=a[other]).all() and (a==a[same]).all() and (np.arange(len(a))!=same).all()
    return torch.from_numpy(other),torch.from_numpy(same)

class Model(nn.Module):
    def __init__(self,width,share):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(196,width),nn.GELU(),nn.LayerNorm(width))
        self.head=nn.Linear(width,10)
        self.cells=nn.ModuleList(nn.Sequential(nn.Linear(width*2,width),
                                  nn.GELU(),nn.LayerNorm(width)) for _ in range(1 if share else 5))
    def advance(self,step,h,picture):
        # Calls numbered 2 to 6. No memory, residual or skip outside h.
        cell=self.cells[0 if len(self.cells)==1 else step-2]
        return cell(torch.cat((h,picture),dim=-1))
    def forward(self,x,show):
        z=self.encode(x)
        h=z
        states=[h]
        for k in range(2,7):
            h=self.advance(k,h,z if k<=3 else z*show[k-4])
            states.append(h)
        return self.head(torch.stack(states))

def fit(x,y,name,seed):
    torch.manual_seed(seed)
    net=Model(*MODELS[name])
    g=torch.Generator().manual_seed(seed+786)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for it in range(900):
        i=torch.randint(len(y),(192,),generator=g)
        show=torch.randint(2,(3,len(i),1),generator=g)
        logits=net(x[i],show)
        loss=F.cross_entropy(logits.reshape(-1,10),y[i].repeat(6))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()

def path(net,h,z,zd,route):
    pred=[net.head(h).argmax(1)]
    pictures={'x':z,'d':zd,'0':torch.zeros_like(z)}
    for k,s in enumerate(ROUTES.get(route) or EXTRA[route],4):
        h=net.advance(k,h,pictures[s])
        pred.append(net.head(h).argmax(1))
    return torch.stack(pred).numpy()

@torch.no_grad()
def measure(net,x,y,other,same):
    z=net.encode(x)
    h=net.advance(3,net.advance(2,z,z),z)
    n,w=h.shape
    g=torch.Generator().manual_seed(32701+w)
    mask=torch.rand(n,w,generator=g).argsort(1)<w//2
    half=torch.where(mask,h[other],h)
    noise=F.normalize(torch.randn(n,w,generator=g),dim=1)*(half-h).norm(dim=1,keepdim=True)
    assert torch.allclose(noise.norm(dim=1),(half-h).norm(dim=1),rtol=1e-5,atol=1e-6)
    states=dict(clean=h,half=half,full=h[other],noise=h+noise,same=h[same])
    preds={(cut,r):path(net,states[cut],z,z[other],r) for cut in CUTS for r in ROUTES}
    # With no access to the recipient, a full replacement must be the donor.
    for r,origin in [('off','off'),('donor','original')]:
        assert np.array_equal(preds['full',r],preds['clean',origin][:,other.numpy()])
    for r in EXTRA:
        preds['clean',r]=path(net,h,z,z[other],r)
    return preds

def counts(pred,y,other,same):
    y=y.numpy()
    good=(pred['clean','off'][0]==y)
    accepted={}
    rows=[]
    for cut in CUTS:
        ref=same.numpy() if cut=='same' else other.numpy()
        both=good & good[ref]
        post=pred[cut,'off'][0]
        broken=both & (post!=y)
        accepted[cut]=broken
        for route in ROUTES:
            pr=pred[cut,route]
            assert np.array_equal(pr[0],post)
            for k,yi in enumerate(pr,3):
                rows.append(dict(cut=cut,route=route,step=k,n=len(y),both=both.sum(),
                    correct=(yi==y).sum(),donor_answer=(yi==y[other.numpy()]).sum(),
                    broken=broken.sum(),back=(broken & (yi==y)).sum(),
                    switched=(broken & (yi==y[other.numpy()])).sum(),
                    newly_lost=(both & ~broken & (yi!=y)).sum()))
    return rows,accepted

def susceptibility(answers,y,other,seed):
    a=y.numpy()
    b=a[other.numpy()]
    common=np.ones(len(a),dtype=bool)
    for pred in answers.values():
        good=pred['clean','original'][0]==a
        common &= good & good[other.numpy()] & (pred['clean','original'][-1]==a)
    rows=[]
    for m,pred in answers.items():
        for r in ['original','off',*EXTRA,'replaced']:
            pr=(pred['full','original'] if r=='replaced' else pred['clean',r])[-1]
            rows.append(dict(seed=seed,model=m,route=r,n=common.sum(),
                        wrong=(common & (pr!=a)).sum(),chosen=(common & (pr==b)).sum()))
    return rows

@torch.no_grad()
def export_demo(net,p,xt,yt,other):
    import json
    z=net.encode(xt)
    a=net.head(z).argmax(1)
    b=net.head(net.advance(2,z,z)).argmax(1)
    rows=[]
    for i in range(30):
        row=dict(index=i,true=int(yt[i]),donor_index=int(other[i]),donor=int(yt[other[i]]))
        for name,cut,r in [('original','full','original'),('off','full','off'),
                          ('donor_view','full','donor'),('clean','clean','original'),
                          ('half','half','original'),('noise','noise','original')]:
            row[name]=[int(a[i]),int(b[i]),int(p['clean','off'][0,i])]+p[cut,r][:,i].tolist()
        rows.append(row)
    (ROOT/'demo.json').write_text(json.dumps(rows,indent=1)+'\n')

def run(seeds=SEEDS,save=True):
    (x,y),(xt,yt)=data()
    other,same=pairs(yt)
    rows=[]; overlap=[]; examples=[]; extra=[]
    for seed in seeds:
        answers={}; bad={}
        for m in MODELS:
            net=fit(x,y,m,seed)
            p=measure(net,xt,yt,other,same)
            batch,bad[m]=counts(p,yt,other,same)
            answers[m]=p
            size=sum(x.numel() for x in net.parameters())
            rows.extend(dict(seed=seed,model=m,params=size,**r) for r in batch)
            print(seed,m,size,'clean, half, full accuracy (x3)',
                  [round(float((p[c,'original'][-1]==yt.numpy()).mean()),3) for c in CUTS[:3]],flush=True)
            if seed==60 and m=='shared':
                if save:export_demo(net,p,xt,yt,other)
                # First 30 eligible broken pairs per treatment in test order.
                for cut in ['half','full']:
                    for i in np.flatnonzero(bad[m][cut])[:30]:
                        for route in ROUTES:
                            examples.append(dict(index=i,true=int(yt[i]),donor_index=int(other[i]),
                                  donor=int(yt[other[i]]),cut=cut,route=route,
                                  before=int(p['clean','off'][0,i]),
                                  **{f'answer{k}':int(v) for k,v in enumerate(p[cut,route][:,i],3)}))
        extra.extend(susceptibility(answers,yt,other,seed))
        for cut in ['half','full','noise']:
            common=np.logical_and.reduce([bad[m][cut] for m in MODELS])
            assert common.sum()>0
            for m in MODELS:
                for r in ROUTES:
                    ok=answers[m][cut,r][-1]==yt.numpy()
                    overlap.append(dict(seed=seed,model=m,cut=cut,route=r,
                                      broken=common.sum(),back=(common & ok).sum()))
    out=[pd.DataFrame(a) for a in (rows,overlap,examples,extra)]
    if save:
        for f,d in zip(['counts','common','examples','extra'],out):
            d.to_csv(ROOT/(f+'.csv'),index=False)
    return out

if __name__=='__main__':
    run()
