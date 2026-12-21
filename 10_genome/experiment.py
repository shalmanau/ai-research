"""One artificial ancestor, two directions per axis, a recurrent shared program."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).resolve().parent
MODES=['conserve','skip','plain','decay','coords','dense']
SEEDS=range(40,52)
SETS=['mnist','fashion']
N=12
DIRECTIONS=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
THRESHOLD=.45

def dataset(name):
    with np.load(ROOT/'images.npz') as data:
        val=lambda tag: torch.from_numpy(data[name+'_'+tag])
        x=val('train_x').flatten(1).float()/(16*255)
        y=val('train_y').long()
        # integer sums make the images of one object exactly nested
        full=F.pad(val('test_x').float(),(2,2,2,2))
        test={d:F.avg_pool2d(full[:,None],32//(2**d)).flatten(1)/255 for d in (3,4,5)}
        answer=val('test_y').long()
    assert x.shape==(6000,64) and test[5].shape==(10000,1024)
    return x,y,test,answer

class Retina(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        k=16 if mode=='dense' else 24
        if mode=='dense':
            self.table=nn.Parameter(torch.randn(64,k)*.1)
        else:
            self.program=nn.Sequential(nn.Linear(N+2,24),nn.Tanh(),nn.Linear(24,N),nn.Tanh())
            self.transmit=nn.Linear(N,k)
        self.head=nn.Linear(k,10)
        self.b=nn.Parameter(torch.zeros(k))

    def divide(self,h,depth):
        # [number of parents, four tentative children, internal state]
        parent=h[:,None,:].expand(-1,4,-1)
        z=torch.cat([parent,DIRECTIONS.expand(len(h),4,2)],-1)
        g=self.program(z)
        if self.mode=='plain':
            return g
        if self.mode=='skip':
            return parent+g
        assert self.mode in ('conserve','decay')
        gain=.65**depth if self.mode=='decay' else 1.
        return parent+gain*(g-g.mean(1,keepdim=True))

    def grow(self,depth=3,erase=False):
        assert self.mode not in ('coords','dense')
        h=torch.zeros(1,N)
        for t in range(depth):
            if erase and t==depth-1:
                h=torch.zeros_like(h)
            side=2**t
            children=self.divide(h,t)
            # Convert quadrant order to row-major order
            h=children.reshape(side,side,2,2,N).transpose(1,2).reshape(-1,N)
        return h

    def weights(self,depth=3,erase=False):
        if self.mode=='dense':
            return self.table if depth==3 else enlarge(self.table,depth)
        if self.mode=='coords':
            # A static generator from absolute positions, regardless of scale
            side=2**depth
            v=(2*torch.arange(side)+1)/side-1
            pos=torch.cartesian_prod(v,v)
            h=torch.zeros(len(pos),N)
            for _ in range(3):
                h=self.program(torch.cat([h,pos],1))
        else:
            h=self.grow(depth,erase)
        return self.transmit(h)

    def forward(self,x,w=None):
        if w is None:
            w=self.weights()
        return self.head(F.gelu((x@w)*(24/x.shape[1])+self.b))

def enlarge(w,depth):
    # Bilinear interpolation of the exact 8 x 8 weight map
    img=w.T.reshape(1,-1,8,8)
    return F.interpolate(img,size=(2**depth,)*2,mode='bilinear',align_corners=False).flatten(2)[0].T

def fit(mode,seed,x,y):
    torch.manual_seed(seed)
    net=Retina(mode)
    opt=torch.optim.Adam(net.parameters(),lr=.007)
    ids=torch.randint(len(x),(900,128),generator=torch.Generator().manual_seed(seed+5000))
    for j in ids:
        opt.zero_grad()
        F.cross_entropy(net(x[j]),y[j]).backward()
        opt.step()
    return net.eval()

def pack(leaves,level,values,position,h,d):
    side=2**(5-d)
    row,col=position.T
    weights=values(h)
    for i,(r,c) in enumerate(zip(row.tolist(),col.tolist())):
        block=(slice(r*side,(r+1)*side),slice(c*side,(c+1)*side))
        leaves[block]=weights[i]
        level[block]=d

@torch.no_grad()
def adaptive(net,matched=None,gen=None,threshold=THRESHOLD,choice='random'):
    """Stop using only a node's state and candidate children. No image is read.
    The returned full grid is a vectorised representation of variable-sized sensors.
    """
    assert net.mode=='conserve'
    h=net.grow()
    position=torch.cartesian_prod(torch.arange(8),torch.arange(8))
    grid=torch.zeros(32,32,24)
    levels=torch.zeros(32,32,dtype=torch.long)
    counts=[]
    for d in (3,4):
        if not len(h):
            counts.append(0)
            continue
        cand=net.divide(h,d)
        w=net.transmit(h)
        dist=(net.transmit(cand)-w[:,None,:]).square().mean((1,2)).sqrt()
        score=dist/(w.square().mean(1).sqrt()+.1)
        if matched is None:
            split=score<threshold
        else:
            split=torch.zeros(len(h),dtype=torch.bool)
            if choice=='random':
                order=torch.randperm(len(h),generator=gen)
            elif choice in ('outside','inside'):
                # Reproducible tie order (row then column) before sorting by centre distance
                row_major=(position[:,0]*(2**d)+position[:,1]).argsort()
                radius=((position[row_major].float()+.5-2**(d-1))**2).sum(1)
                order=row_major[torch.argsort(radius,descending=(choice=='outside'),stable=True)]
            else:
                raise ValueError(choice)
            split[order[:matched[d-3]]]=True
        counts.append(int(split.sum()))
        pack(grid,levels,net.transmit,position[~split],h[~split],d)
        position=(position[split,None,:]*2+((DIRECTIONS.long()+1)//2)).reshape(-1,2)
        h=cand[split].reshape(-1,N)
    pack(grid,levels,net.transmit,position,h,5)
    assert levels.min()>=3
    assert (4.**(levels.double()-5)).sum().item()==64+3*sum(counts)
    return grid.flatten(0,1),levels,counts

@torch.no_grad()
def evaluate(net,name,seed,test,y,save):
    result={'dataset':name,'seed':seed,'mode':net.mode,
            'parameters':sum(p.numel() for p in net.parameters())}
    def acc(pred):
        return (y==pred).double().mean().item()
    pred0=net(test[3]).argmax(1)
    w=net.weights()
    result['acc8']=acc(pred0)
    if net.mode not in ('coords','dense'):
        result['erased8']=acc(net(test[3],net.weights(3,True)).argmax(1))
    snaps={}
    for d in [4,5]:
        suffix=str(2**d)
        large=net.weights(d)
        pred=net(test[d],large).argmax(1)
        result['acc'+suffix]=acc(pred)
        result['agreement'+suffix]=(pred0==pred).double().mean().item()
        result['bilinear'+suffix]=acc(net(test[d],enlarge(w,d)).argmax(1))
        # Every parent response for a constant image patch should be unchanged
        m=2**(d-3)
        back=large.reshape(8,m,8,m,-1).mean((1,3)).flatten(0,1)
        result['drift'+suffix]=(back-w).abs().max().item()
        if net.mode in ('conserve','decay'):
            assert result['drift'+suffix]<1e-5
    new_rows=[]
    if net.mode=='conserve':
        grid,levels,counts=adaptive(net)
        assert torch.allclose(adaptive(net,threshold=10000)[0],net.weights(5),atol=2e-6)
        assert torch.allclose(adaptive(net,threshold=0)[0].reshape(8,4,8,4,24)[:,0,:,0].reshape(64,24),w,atol=2e-6)
        mixed=net(test[5],grid).argmax(1)
        result.update(splits3=counts[0],splits4=counts[1],leaves=64+3*sum(counts),local=acc(mixed))
        gen=torch.Generator().manual_seed(8500+seed)
        for rep in range(12):
            other,_,same=adaptive(net,counts,gen)
            assert counts==same
            rnd=net(test[5],other).argmax(1)
            new_rows.append(dict(dataset=name,seed=seed,repeat=rep,splits3=same[0],splits4=same[1],accuracy=acc(rnd)))
        result['random']=np.mean([r['accuracy'] for r in new_rows])
        # Additional diagnostic after viewing the first spatial map
        for variant in ['outside','inside']:
            alt,_,same=adaptive(net,counts,choice=variant)
            assert counts==same
            result[variant]=acc(net(test[5],alt).argmax(1))
        if save and name=='mnist':
            ids=torch.tensor([int((y==i).nonzero()[0].item()) for i in range(10)])
            payload=dict(seed=seed,levels=levels.tolist(),leaves=result['leaves'],
                         inputs=(test[5][ids]*255).round().int().reshape(-1,32,32).tolist(),
                         outputs=mixed[ids].tolist(),test_ids=ids.tolist(),splits=counts)
            (ROOT/'demo.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
            for d in range(6):
                snaps['w'+str(d)]=net.weights(d).numpy()
            snaps.update(levels=levels.numpy(),grid=grid.numpy())
            np.savez_compressed(ROOT/'demo.npz',**snaps)
            np.savez(ROOT/'dna.npz',**{k:v.numpy() for k,v in net.state_dict().items()})
    return result,new_rows

def run(seeds=SEEDS,save=True):
    rows,randoms=[],[]
    start=time.process_time()
    for name in SETS:
        x,y,test,answer=dataset(name)
        for seed in seeds:
            for mode in MODES:
                net=fit(mode,seed,x,y)
                row,rr=evaluate(net,name,seed,test,answer,save and seed==SEEDS[0])
                rows.append(row)
                randoms+=rr
            print(name,seed,'CPU',round(time.process_time()-start,1),'s',flush=True)
    table=pd.DataFrame(rows)
    controls=pd.DataFrame(randoms)
    if save:
        table.to_csv(ROOT/'runs.csv',index=False)
        controls.to_csv(ROOT/'random_trees.csv',index=False)
    return table,controls

if __name__=='__main__':
    run()
