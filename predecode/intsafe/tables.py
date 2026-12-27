"""Audit raw integer equality, seeded repeats, binary decisions, class switches, logits and paired timing."""
from pathlib import Path
import numpy as np
import gzip,json,csv,hashlib,sys,math,statistics
from collections import Counter
def read(path):return json.loads(gzip.decompress(Path(path).read_bytes()))
def sha(blob):return hashlib.sha256(blob).hexdigest()
def save(name,rows):
    with open('results/'+name+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def interval(diff):
    # Paired iid resampling by input, not treating different repetitions as new inputs.
    d=np.asarray(diff)
    rng=np.random.default_rng(4336109)
    v=np.concatenate([d[rng.integers(0,len(d),(400,len(d)))].mean(1) for _ in range(25)])
    return tuple(np.percentile(v,[2.5,97.5]))
def mcnemar(x,y):
    # Exact two-sided binomial tail on the discordant correctness outcomes.
    l=int(np.sum((x==1)&(y==0)));r=int(np.sum((x==0)&(y==1)))
    s=l+r
    return min(1.,2*sum(math.comb(s,i) for i in range(min(l,r)+1))/(1<<s))
def labels(tag):
    if tag=='rte':
        with open('factcheck/portability/per_pair.csv') as f:
            return {int(r['idx']):int(r['gold_entailment']) for r in csv.DictReader(f)}
    if tag=='qnli':
        # Load public labels only in this offline report, never at inference.
        import pyarrow as pa,pyarrow.parquet as pq,urllib.request
        x=json.loads(Path('factcheck/multi_files.json').read_text())
        url,dig,size=x['tasks']['qnli']['file']
        with urllib.request.urlopen(url,timeout=60) as f:b=f.read()
        assert len(b)==size and sha(b)==dig
        rows=pq.ParquetFile(pa.BufferReader(b)).read(columns=['idx','label'],use_threads=False).to_pylist()
        return {r['idx']:int(r['label']==0) for r in rows}
    raise KeyError(tag)
def pred(x):
    return x.argmax(1) if x.shape[1]>1 else (x[:,0]>=0).astype(int)
def overall(path,out):
    d=read(path);meta=d['metadata'];runs=d['runs'];tag=meta.get('tag','rte')
    assert d['complete']
    print(out,'host',meta['host']['model'],'engine',meta['version'],'rounds',meta['rounds'])
    ids=meta['ids']
    assert len(ids)==len(set(ids))
    true=labels(tag)
    gold=np.array([true[i] for i in ids]);n=len(gold)
    entries=[]
    z={m:np.asarray(r['logits'],np.float32) for m,r in runs.items()}
    for m,r in runs.items():
        assert len(z[m])==n and np.isfinite(z[m]).all()
        assert r['repeats']==[sha(z[m].astype('<f4').tobytes())]*meta['rounds'],m
        t=np.asarray(r['times'])
        assert t.shape==(meta['rounds'],meta['packages']) and t.min()>0
    basekey='direct' if 'direct' in z and 'avx512_vnni' in meta['host']['flags'] else 'ordinary'
    origin=z[basekey]
    ref=z['flag']
    initial=((pred(origin)==1)==gold).astype(int)
    timings={m:np.asarray(v['times']).sum(1) for m,v in runs.items()}
    for mode,x in z.items():
        who=pred(x);binary=(who==1).astype(int);ok=(binary==gold).astype(int)
        tp,tn,fp,fn=map(int,(np.sum((gold==1)&(binary==1)),np.sum((gold==0)&(binary==0)),np.sum((gold==0)&(binary==1)),np.sum((gold==1)&(binary==0))))
        delta=100*(ok-initial)
        lo,hi=interval(delta);info=runs[mode]['design'];time=timings[mode]
        freq=np.bincount(who,minlength=3)
        row=dict(model=tag,mode=mode,n=n,target=int(gold.sum()),cl0=int(freq[0]),cl1=int(freq[1]),cl2=int(freq[2]),
            TP=tp,TN=tn,FP=fp,FN=fn,correct=int(ok.sum()),acc=ok.mean(),gain_pp=delta.mean(),lo=lo,hi=hi,
            p=mcnemar(ok,initial),baseline=basekey,different_base=int(np.sum(binary!=(pred(origin)==1))),
            different_flag=int(np.sum(binary!=(pred(ref)==1))),class_diff_flag=int(np.sum(who!=pred(ref))),
            changed_logits=int((x!=ref).sum()),max_abs_flag=float(np.max(abs(x-ref))),
            seconds=float(np.median(time)),fast=float(time.min()),slow=float(time.max()),relative_to_flag=float(time.sum()/timings['flag'].sum()),
            cpu_median=float(np.median(np.asarray(runs[mode]['cpu']).sum(1))) if 'cpu' in runs[mode] else '',bytes=info['bytes'],
            sha=runs[mode]['repeats'][0])
        entries.append(row)
        print(mode,'hist',freq.tolist(),'correct',row['correct'],'diff(flag)',row['different_flag'],row['changed_logits'],
            'gain',round(row['gain_pp'],2),'s',round(row['seconds'],3),'vs flag',round(row['relative_to_flag'],3))
    save(out,entries)
    if 'arithmetic' in d:
        parts=d['arithmetic'];assert len(parts)==38 and len({p['node'] for p in parts})==len(parts)
        save(out+'-raw',parts)
        for k in ('safe','flag','widen'):
            assert all(p[k]==0 for p in parts)
        print('cells',sum(p['outputs'] for p in parts),'raw errors',sum(p['ordinary'] for p in parts),
            'identity',sum(p['identity'] for p in parts),'max',max(p['ordinary_max'] for p in parts))
    return entries
def micro(path,out):
    d=read(path)
    rows=[]
    for mat in d['rows']:
        for method,s in mat['times'].items():
            tm=np.median(s)
            rows.append(dict(node=mat['node'],m=mat['m'],k=mat['k'],n=mat['n'],method=method,errors=mat['errors'][method],
            median_ms=1000*tm,low_ms=1000*min(s),high_ms=1000*max(s),reps=len(s),loops=mat['loops'],
            vs_flag=tm/np.median(mat['times']['flag']),vs_direct=tm/np.median(mat['times']['direct'])))
    save(out,rows)
    print(out,'grids',len(d['rows']),'rows',len(rows))
def profile():
    d=read('data/cglocal/ci-profile.json.gz')
    assert max(a['max_drift'] for a in d['changes'])==0 and sum(a['outputs'] for a in d['changes'])==277
    table=[]
    for valid in (False,True):
        for variant in ('node','unique','product'):
            sums=Counter()
            for r in d['records']:
                if valid and not r['valid']:continue
                factor={'node':len(r['ops']),'unique':1,'product':sum(n for _,_,n in r['ops'])}[variant]
                sums.update({k:v*factor for k,v in r.items() if k not in ('ops','batch','valid')})
            table.append(dict(used='valid' if valid else 'all',scale=variant,**sums))
    save('ci-profile',table)
    assert all(r['pair_min']<=r['box_min'] for r in table)
    print('CI byte counts',table[0])
def main():
    profile()
    for path,save_as in [('data/cglocal/cg-amd.json.gz','cg-amd'),('data/cfcheck/cfcheck.json.gz','cf-xeon'),
                    ('data/cfkernel/cj-rte.json.gz','cj-rte'),('data/cfkernel/cj-qnli.json.gz','cj-qnli')]:
        if Path(path).exists():overall(path,save_as)
    for path,save_as in [('data/cglocal/cj-micro-amd.json.gz','cj-micro-amd'),('data/cfkernel/cj-micro.json.gz','cj-micro')]:
        if Path(path).exists():micro(path,save_as)
if __name__=='__main__':main()
