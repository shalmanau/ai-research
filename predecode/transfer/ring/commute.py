"""Intervene on parts of the hidden states discarded by the final two-sided read."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PHASE_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import math,json,csv,collections,argparse,time,hashlib
import phase
import torch as t
from torch.nn import functional as F
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path,nargs='?',default=Path('../data/loop'))
parser.add_argument('--out',type=Path,default=Path('results/ring/commute'))
parser.add_argument('--summary',action='store_true')
args=parser.parse_args()
OUT=args.out
OUT.mkdir(exist_ok=True,parents=True)
FIELDS=('acc','bpb','changed','state_mse')
SEEDS=phase.SEEDS
t.set_grad_enabled(False)

def join(a,b):return t.cat((a[...,:32],b[...,32:]),dim=-1)
def side(model,x):
    # For 256 targets the two observed ranges are [120,383) and [129,392).
    h=model.embed(x[:,120:392])
    for gap in (1,2,4):
        z=join(h[:,gap:],h[:,:-gap])
        h=z+model.blocks[0](z)
    return h[:,:256].contiguous(),h[:,9:].contiguous()

def direct(model,a,b):
    H=lambda z:z+model.blocks[0](z)
    G=lambda z:H(H(z))
    p=join(a,b)
    pre=join(G(a),G(b))
    post=G(p)
    return p,pre,post

def fit(model,dev):
    saved=collections.defaultdict(list)
    for x in dev.long().split(16):
        a,b=side(model,x)
        p,pre,post=direct(model,a,b)
        for k,v in dict(left=a[...,32:],right=b[...,:32],raw=pre-p,post=pre-post).items():
            saved[k].append(v.flatten(0,1))
    z={k:t.cat(v) for k,v in saved.items()}
    for k in ('left','right','raw','post'):z['mean_'+k]=z[k].mean(0)
    return z

def keys(x,s):
    t1=x[:,128+s:384+s].flatten().numpy().astype(np.int32)
    t2=x[:,128+2*s:384+2*s].flatten().numpy().astype(np.int32)
    return t1,t1*256+t2

def draw(dev,x):
    rng=np.random.default_rng(99169)
    selected={};rates={}
    for s,k in ((-1,'left'),(1,'right')):
        choices=rng.integers(256*len(dev),size=256*len(x))
        selected[k+'0']=choices.copy()
        for depth,(donor,query) in enumerate(zip(keys(dev,s),keys(x,s)),1):
            order=np.argsort(donor,kind='stable')
            values=donor[order]
            first=values.searchsorted(query)
            n=values.searchsorted(query,side='right')-first
            matched=n>0
            # Consume a fixed number of draws, even on a failed lookup. Otherwise
            # preceding matches containing the focal token could alter its donor index.
            u=rng.random(len(query))
            ranks=first[matched]+(u[matched]*n[matched]).astype(int)
            choices[matched]=order[ranks]
            assert np.array_equal(donor[choices[matched]],query[matched])
            name=f'{k}{depth}'
            selected[name]=choices.copy()
            rates[name]=float(matched.mean())
    sha=hashlib.sha256(np.stack(list(selected.values())).tobytes()).hexdigest()
    return {k:t.from_numpy(v.reshape(-1,256)) for k,v in selected.items()},rates,sha

def test(model,dev,cal,x):
    selected,rates,sha=draw(dev,x)
    # Changing every held-out center used by a donor choice independently must not change its keys.
    demo=x[:4].clone()
    j=t.arange(len(demo));changed=j*64
    demo[j,128+changed]=(demo[j,128+changed].long()+117).remainder(256).byte()
    for s in (-1,1):
        for a,b in zip(keys(demo,s),keys(x[:4],s)):
            pos=(j*256+changed).numpy()
            assert np.array_equal(a[pos],b[pos])
    before,_,_=draw(dev,x[:4])
    after,_,_=draw(dev,demo)
    for k in before:assert t.equal(before[k][j,changed],after[k][j,changed])
    out=collections.defaultdict(list)
    H=lambda z:z+model.blocks[0](z)
    G=lambda z:H(H(z))
    worst=0.
    for i,xb in enumerate(x.long().split(16)):
        sl=slice(16*i,16*i+len(xb))
        a,b=side(model,xb)
        p,pre,post=direct(model,a,b)
        def donor(left,right):
            x1=t.cat((a[..., :32],left),-1)
            x2=t.cat((right,b[..., 32:]),-1)
            assert t.equal(join(x1,x2),p)
            return join(G(x1),G(x2))
        if i==0:
            swapped=donor(b[...,32:],a[...,:32])
            worst=float((swapped-post).abs().max())
            assert worst<1e-5,worst
        candidates=dict(pre=pre,post=post,raw=p,left_only=join(pre,post),right_only=join(post,pre),
                        raw_mean=p+cal['mean_raw'],post_mean=post+cal['mean_post'])
        candidates['mean_halves']=donor(cal['mean_left'].expand_as(a[...,32:]),cal['mean_right'].expand_as(b[...,:32]))
        for k in range(3):
            candidates['donor'+str(k)]=donor(cal['left'][selected[f'left{k}'][sl]],cal['right'][selected[f'right{k}'][sl]])
        y=xb[:,128:384]
        for label,z in candidates.items():
            logits=model.head(model.norm(H(z)))
            choose=logits.argmax(-1)
            if label=='pre':base=choose
            bp=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view_as(y)/math.log(2)
            fields=((choose==y).float(),bp,(base!=choose).float(),(z-pre).square().mean(-1))
            out[label].append(t.stack([v.mean(1) for v in fields],1).numpy())
    return {k:np.concatenate(v) for k,v in out.items()},rates,sha,worst

def run(seed,dev,tests):
    key=f'commute-s{seed}'
    path=OUT/(key+'.json')
    if path.exists() and path.with_suffix('.npz').exists():return
    start=time.monotonic()
    src=args.source/f'loop-tied-s{seed}'
    net=phase.Net('old6')
    net.load_state_dict(t.load(src.with_suffix('.pt'),weights_only=True,map_location='cpu'))
    net.eval()
    cal=fit(net,dev)
    old=json.loads(src.with_suffix('.json').read_text())
    with np.load(src.with_suffix('.npz')) as file:previous=dict(file)
    meta=dict(seed=seed,dev_sha=phase.arrayhash(dev),fields=FIELDS,results={})
    arrays={}
    for split,(x,g) in tests.items():
        assert phase.arrayhash(x)==old['eval'][split]['sha']
        assert np.array_equal(g,previous[split+'_docs'])
        y,rates,sha,err=test(net,dev,cal,x)
        arrays[split+'_docs']=g
        ref={}
        for k,name in (('pre','r8_d6'),('raw','r8')):
            diff=y[k][:,:2]-previous[split][:,old['heads'].index(name),:2]
            ref[k]=dict(hit_difference=int(np.abs(diff[:,0]).sum()*256),max_bpb=float(np.max(np.abs(diff[:,1]))))
            assert ref[k]['max_bpb']<1e-4 and ref[k]['hit_difference']<=1,ref
        for k,v in y.items():
            assert v.shape==(320,4) and np.isfinite(v).all()
            arrays[f'{split}_{k}']=v
        print(seed,split,'elapsed',round(time.monotonic()-start,1),' '.join(f'{k}={100*v[:,0].mean():.3f}' for k,v in y.items()),flush=True)
        meta['results'][split]=dict(sha=phase.arrayhash(x),rates=rates,donor_sha=sha,swap_error=err,reference=ref)
    np.savez_compressed(path.with_suffix('.npz'),**arrays)
    path.write_text(json.dumps(meta,indent=2))

def save(rows,name):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def summarize():
    rows=[];effects=[];meta={}
    for split in ('pg','wiki'):
        packs=collections.defaultdict(list)
        for seed in SEEDS:
            path=OUT/f'commute-s{seed}.json'
            desc=json.loads(path.read_text())
            assert desc['seed']==seed and tuple(desc['fields'])==FIELDS
            if 'dev' in meta:assert desc['dev_sha']==meta['dev']
            meta['dev']=desc['dev_sha']
            for field in ('sha','donor_sha','rates'):
                q=desc['results'][split][field]
                if (split,field) in meta:assert meta[split,field]==q
                meta[split,field]=q
            with np.load(path.with_suffix('.npz')) as file:
                docs=file[f'{split}_docs']
                for label in file.files:
                    if not label.startswith(split+'_') or label.endswith('_docs'):continue
                    a=file[label].astype(float)
                    a[:,[0,2]]*=100
                    packs[label[len(split)+1:]].append(np.stack([a[docs==j].mean(0) for j in np.unique(docs)]))
        scores={k:np.stack(v) for k,v in packs.items()}
        for name,x in scores.items():
            rows.append(dict(split=split,method=name,**dict(zip(FIELDS,x.mean((0,1))))))
        pairs=[(name,'pre') for name in scores if name!='pre']
        pairs.extend([('donor0','post'),('donor1','donor0'),('donor2','donor1'),('post_mean','post'),('raw_mean','raw')])
        n=scores['pre'].shape[1]
        rng=np.random.default_rng(33271)
        w=rng.multinomial(n,np.full(n,1/n),size=10000)/n
        for a,b in pairs:
            diff=scores[a]-scores[b]
            tstat=diff.mean(0)
            lo,hi=np.percentile(w@tstat,[2.5,97.5],axis=0)
            row=dict(split=split,left=a,right=b)
            for i,k in enumerate(FIELDS):
                row[k]=tstat[:,i].mean();row[k+'_lo']=lo[i];row[k+'_hi']=hi[i]
            for s,v in zip(SEEDS,diff[:,:,0].mean(1)):row[f'acc_{s}']=v
            effects.append(row)
        print(split,'coverage',meta[split,'rates'],flush=True)
    save(rows,'means.csv');save(effects,'effects.csv')

if __name__=='__main__':
    assert not phase.SMOKE
    if not args.summary:
        tr,dev,tests=phase.corpora()
        del tr
        for s in SEEDS:run(s,dev,tests)
    summarize()
