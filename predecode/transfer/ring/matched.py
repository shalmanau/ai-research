"""Empirical diagnostics using natural text, exact averages over all matching donors."""
from crossover import Cross, CK, OUT, data
import os,json,csv,math,itertools,sys
from pathlib import Path
import numpy as np
import torch as t
ROOT=Path('results/ring/matched')
ROOT.mkdir(exist_ok=True,parents=True)
RAD=9

def match(x,keys):
    """Integer group labels, group-block labels, number of eligible cross-block donors."""
    rows=np.repeat(np.arange(len(x)),x.shape[1]-2*RAD)
    a=np.stack([x[:,RAD+s:x.shape[1]-RAD+s].reshape(-1) for s in keys],axis=1)
    groups=np.unique(a,axis=0,return_inverse=True)[1].reshape(-1)
    gb=np.unique(groups.astype(np.int64)*len(x)+rows,return_inverse=True)[1].reshape(-1)
    n=np.bincount(groups)[groups]-np.bincount(gb)[gb]
    return groups,gb,n

def weights(info,y,use):
    # For donor j and byte c, compute the total weight assigned by all selected
    # targets i with true byte c. Donors in the same 65-byte block are excluded.
    g,h,n=info
    val=use.astype(float)/np.maximum(n,1)
    def mass(k):
        a=np.bincount(k.astype(np.int64)*256+y,weights=val,minlength=(int(k.max())+1)*256)
        return a.reshape(-1,256)[k]
    w=mass(g)-mass(h)
    assert w.min()>=-1e-8 and np.isclose(w.sum(),use.sum())
    return w.astype('float32')

def score(pred,neglog,truth,use,info):
    if not use.any():return (np.nan,np.nan)
    ii=np.arange(len(truth))
    if info is None:
        return (100*float((pred[use]==truth[use]).mean()),float(neglog[ii[use],truth[use]].mean()))
    w=weights(info,truth,use)
    acc=100*float(w[ii,pred].sum(dtype=np.float64))/use.sum()
    ce=float(np.einsum('ij,ij->',w,neglog,dtype=np.float64))/use.sum()
    return acc,ce

def naive_check():
    rng=np.random.default_rng(591)
    x=rng.integers(2,size=(4,27),dtype='uint8')
    y=x[:,RAD:-RAD].reshape(-1)
    pred=rng.integers(3,size=len(y));neglog=rng.uniform(size=(len(y),256))
    for offsets in [(-1,1),(-1,1,-2,2),(-1,1,-9,9)]:
        info=match(x,offsets)
        use=info[2]>0
        actual=score(pred,neglog,y,use,info)
        ref=[]
        rows=np.repeat(np.arange(len(x)),9)
        k=np.stack([x[:,RAD+s:x.shape[1]-RAD+s].reshape(-1) for s in offsets],axis=1)
        for i in np.flatnonzero(use):
            cand=np.flatnonzero((rows!=rows[i]) & (k==k[i]).all(1))
            assert len(cand)==info[2][i]
            ref.append((100*np.mean(pred[cand]==y[i]),np.mean(neglog[cand,y[i]])))
        assert np.allclose(np.mean(ref,axis=0),actual,atol=2e-6),(np.mean(ref,axis=0),actual)

def schemes(x,threshold):
    nearest=match(x,(-1,1))
    for side,near,far in [('both',(-2,2),(-9,9)),('left',(-2,),(-9,)),('right',(2,),(9,))]:
        opt={'nearest':nearest,'near':match(x,(-1,1)+near),'far':match(x,(-1,1)+far)}
        use=np.logical_and.reduce([item[2]>=threshold for item in opt.values()])
        for name,info in [('own',None),*opt.items()]:
            yield side,name,use,info

@t.inference_mode()
def evaluate(name,seed):
    tag=f'{name}1_{seed}_1000'
    z=t.load(CK/(tag+'.pt'),map_location='cpu',weights_only=True)
    net=Cross(name);net.load_state_dict(z['state']);net.eval()
    test,docs=data(65,'test')
    original=np.load(OUT/(tag+'.npz'))
    rows=[]
    for doc in np.unique(docs):
        raw=test[docs==doc].long()
        logits=t.cat([net(a) for a in raw.split(32)])
        pred=logits.argmax(-1)
        observed=(pred==raw).float().mean(1).numpy()
        assert np.array_equal(observed,original['metrics'][docs==doc,1])
        neglog=(-logits.log_softmax(-1)[:,RAD:-RAD]/math.log(2)).reshape(-1,256).numpy()
        pred=pred[:,RAD:-RAD].reshape(-1).numpy()
        y=raw[:,RAD:-RAD].reshape(-1).numpy()
        def add(side,mode,use,info,k):
            acc,ce=score(pred,neglog,y,use,info)
            rows.append(dict(net=name,seed=seed,book=int(doc),threshold=k,side=side,mode=mode,n=int(use.sum()),all_n=len(y),acc=acc,bpb=ce))
        add('all','own',np.ones(len(y),bool),None,0)
        for threshold in (1,5):
            for side,mode,use,info in schemes(raw.numpy(),threshold):
                add(side,mode,use,info,threshold)
    write(ROOT/(tag+'.csv'),rows)
    print(tag,'done',flush=True)

def write(path,rows):
    if rows:
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def summarize():
    rows=[];effects=[];raw=[]
    for path in sorted(ROOT.glob('?1_*_1000.csv')):
        with path.open() as f:raw.extend(csv.DictReader(f))
    seeds=sorted(set(int(r['seed']) for r in raw if r['net']=='A') & set(int(r['seed']) for r in raw if r['net']=='B'))
    if not seeds:return
    lookup={(r['net'],int(r['seed']),int(r['book']),int(r['threshold']),r['side'],r['mode']):np.array([float(r['acc']),float(r['bpb']),int(r['n']),int(r['all_n'])]) for r in raw}
    rng=np.random.default_rng(5704)
    for k,side in [(0,'all')]+list(itertools.product([1,5],['both','left','right'])):
        modes=['own'] if k==0 else ['own','nearest','near','far']
        books=[j for j in range(20) if lookup['A',seeds[0],j,k,side,'own'][2]>0]
        if not books:continue
        samples=rng.integers(len(books),size=(20000,len(books)))
        diffs={}
        def compare(label,diff):
            estimates=diff[samples].mean(1)
            lo,hi=np.percentile(estimates,[2.5,97.5],axis=0)
            mean=diff.mean(0)
            effects.append(dict(**meta,contrast=label,acc_diff=mean[0],acc_low=lo[0],acc_high=hi[0],bpb_diff=mean[1],bpb_low=lo[1],bpb_high=hi[1]))
        for mode in modes:
            allvals=[]
            for net in ('A','B'):
                x=np.array([[lookup[net,s,j,k,side,mode] for j in books] for s in seeds]).mean(0)
                allvals.append(x)
            left,right=allvals
            assert np.array_equal(left[:,2:],right[:,2:])
            meta=dict(threshold=k,side=side,books=len(books),n=int(left[:,2].sum()),avail=int(left[:,3].sum()),seeds=' '.join(map(str,seeds)))
            rows.append(dict(**meta,mode=mode,A_acc=left[:,0].mean(),B_acc=right[:,0].mean(),A_bpb=left[:,1].mean(),B_bpb=right[:,1].mean()))
            diffs[mode]=left[:,:2]-right[:,:2]
            compare(mode+'_A_minus_B',diffs[mode])
        if k:
            for a,b in [('near','far'),('near','nearest'),('far','nearest'),('own','near')]:
                compare(a+'_minus_'+b+'_interaction',diffs[a]-diffs[b])
    write(ROOT/'summary.csv',rows)
    write(ROOT/'effects.csv',effects)

if __name__=='__main__':
    naive_check()
    for arg in sys.argv[1:]:
        for name in ('A','B'):
            if not (ROOT/f'{name}1_{arg}_1000.csv').exists():
                evaluate(name,int(arg))
        summarize()
    summarize()
