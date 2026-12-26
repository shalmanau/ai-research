"""Strict group-held-out checks for the pilot, no recognized strings exported."""
from pageread.net import *
from collections import Counter,defaultdict
import csv,sys,time

def paddle(d,split,scales):
    from pageread.prepare import V,ids,get,meta,doc,window,Image,io,down
    V.INFO['deps']={}
    pp=V.PaddleOCR()
    p=get('test' if split=='test' else 'train')
    opts=meta(p);start=0;images={}
    for g in range(p.num_row_groups):
        imgs=p.read_row_group(g,columns=['image'],use_threads=False)['image']
        for k,r in enumerate(opts[start:start+len(imgs)]):
            key=doc(r)
            if key not in d.keys:continue
            with Image.open(io.BytesIO(imgs[k].as_py()['bytes'])) as z:orig=z.convert('L')
            for scale in scales:
                page=down(orig,scale)
                for j,b,_ in ids(r):
                    im=window(page,orig.size,b)
                    images[key,j,scale]=im.convert('RGB') if im.width and im.height else Image.new('RGB',(1,1),'white')
        start+=len(imgs)
        del imgs
    for scale in scales:
        pred=[]
        begin=time.perf_counter()
        for a in range(0,d.n,28):
            x=[images[u,k,scale] for u,k in zip(d.doc[a:a+28],d.id[a:a+28])]
            pred.extend(map(V.digits,pp.predict(x)))
        yield scale,np.array(pred),time.perf_counter()-begin
def shape(d,f,scale):
    base=defaultdict(Counter);most=Counter(f.target).most_common(1)[0][0]
    for b,y in zip(f.geometry[:,f.views.index(scale)],f.target):base[tuple(b)][y]+=1
    return np.array([base[tuple(b)].most_common(1)[0][0] if tuple(b) in base else most for b in d.geometry[:,d.views.index(scale)]])
def evaluate(split,seed,withpp):
    t0=time.monotonic();d=Data(split);f=Data('fit')
    scales=[192,128,256,-192];scores=[];bar={}
    def score(method,context,scale,pred,seconds=0.):
        correct=pred==d.target
        cer=sum(edit(a,b) for a,b in zip(pred,d.target))/sum(map(len,d.target))
        bar[method,context,scale]=correct
        r=dict(split=split,seed=seed,method=method,context=context,scale=scale,cases=d.n,
               pages=len(d.docs),merchants=len(set(d.group)),exact=correct.sum(),rate=correct.mean(),
               novel=int(d.uniq.sum()),novel_rate=correct[d.uniq].mean(),
               all_page=np.mean([correct[j].all() for j in d.docs]),cer=cer,seconds=seconds)
        scores.append(r)
        print(method,context,scale,correct.sum(),d.n,np.round([r['rate'],r['novel_rate'],r['all_page'],cer],4),flush=True)
    for scale in scales:score('geometry','none',scale,shape(d,f,scale))
    for method in ('self','mean'):
        ck=t.load(C/f'bx-{method}-{seed}.pt',map_location='cpu',weights_only=True)
        assert ck['epoch']==42 and ck['method']==method
        net=Reader(ck['width']).to(memory_format=t.channels_last);net.load_state_dict(ck['state'])
        for scale in scales:
            changes=[method] if method=='self' else ['mean','self','shift','blank','all']
            for ctx in changes:
                begin=time.perf_counter()
                pred=decode(infer(d,net,ctx,scale))
                score(method,ctx,scale,pred,time.perf_counter()-begin)
    if withpp:
        for scale,pred,duration in paddle(d,split,scales):score('PP-OCRv5','none',scale,pred,duration)
    for r in scores:
        test=bar['mean','mean',r['scale']].astype(int)
        base=bar[r['method'],r['context'],r['scale']].astype(int)
        diff=test-base;r.update(fixed=int(np.sum(diff>0)),damaged=int(np.sum(diff<0)))
        v,group=np.unique(d.group,return_inverse=True)
        yd=np.bincount(group,weights=diff);ny=np.bincount(group)
        a=np.random.default_rng(202612).integers(len(v),size=(12000,len(v)))
        lo,hi=np.quantile(yd[a].sum(1)/ny[a].sum(1),[.025,.975])
        r.update(delta=diff.mean(),lo=lo,hi=hi)
    path=Path(f'results/bx-{split}-{seed}.csv')
    with path.open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=scores[0]);w.writeheader();w.writerows(scores)
    print('elapsed',time.monotonic()-t0)
if __name__=='__main__':evaluate(sys.argv[1],int(sys.argv[2]),'pp' in sys.argv)
