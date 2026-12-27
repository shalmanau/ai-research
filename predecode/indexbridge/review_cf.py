"""Recompute selected CF-CV contrasts from archived logits. No source or model writes."""
import hashlib,gzip,math,json,urllib.request
from pathlib import Path
import numpy as np
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
root=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def load(k):
    body=(root/'data'/(k+'.json.gz')).read_bytes()
    item=json.loads(gzip.decompress(body))
    assert item['complete']
    item['artifact_sha']=sha(body)
    return item
def labels(tag):
    if tag=='mnli':
        path=root/'cache/cq/mnli.pq'
        b=path.read_bytes() if path.exists() else urllib.request.urlopen('https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/validation_matched-00000-of-00001.parquet',timeout=60).read()
        assert sha(b)=='7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421'
    else:
        u,d,n=json.loads((root/'factcheck/multi_files.json').read_text())['tasks'][tag]['file']
        with urllib.request.urlopen(u,timeout=60) as f:b=f.read()
        assert len(b)==n and sha(b)==d
    data=pq.ParquetFile(pa.BufferReader(b)).read(columns=['idx','label'],use_threads=False).to_pylist()
    return {r['idx']:((1,2,0)[r['label']] if tag=='mnli' else int(r['label']==0)) for r in data}
def tensors(raw):
    out={}
    if 'runs' in raw:
        for name,value in raw['runs'].items():
            v=np.asarray(value['logits'],dtype='<f4')
            if 'repeats' in value:assert set(value['repeats'])=={sha(v.tobytes())}
            else:assert value['output_sha']==sha(v.tobytes())
            out[name]=v
    else:
        for name,value in raw['outputs'].items():
            v=np.asarray(value,dtype='<f4');assert raw['hashes'][name]==sha(v.tobytes())
            out[name]=v
    assert all(v.ndim==2 and np.isfinite(v).all() for v in out.values())
    return out
def dec(x):return np.argmax(x,axis=1) if x.shape[1]>1 else (x[:,0]>=0).astype(int)
def counts(x):return list(map(int,np.bincount(x,minlength=3)))
def diff(x,y):return int(np.count_nonzero(x!=y))
def intervals(pairs,bs,seed=663726):
    names=list(pairs)
    mat=np.column_stack([np.asarray(x).astype('f8') for k in names for x in pairs[k]])
    grouped=np.add.reduceat(mat,np.arange(0,len(mat),bs),axis=0)
    rng=np.random.default_rng(seed)
    sums=grouped.sum(0)
    reps=[]
    for j in range(20):
        r=rng.multinomial(len(grouped),np.full(len(grouped),1/len(grouped)),size=1000)
        s=r@grouped
        reps.append(s[:,0::2]/np.where(s[:,1::2]>0,s[:,1::2],np.nan))
    ci=np.nanpercentile(np.vstack(reps),[2.5,97.5],axis=0)
    return {name:dict(num=int(sums[2*i]),den=int(sums[2*i+1]),lo=float(ci[0,i]),hi=float(ci[1,i])) for i,name in enumerate(names)}
def arithmetic():
    v=np.arange(-128,128,dtype='i4')
    lo=np.minimum(255*v,0);hi=np.maximum(255*v,0)
    good=(lo[:,None]+lo>=-32768)&(hi[:,None]+hi<=32767)
    assert np.array_equal(good,abs(v[:,None]+v)<=128)
    x=np.arange(256,dtype='i4')
    total=x[:,None]+x
    assert np.array_equal(total<=256,(127*total<=32767)&(-128*total>=-32768))
    assert not np.any((x[:,None]<0)|(x>255))
    count=0
    for c in range(128):
        d=(x-c).clip(0)
        excess=(d[:,None]+d-256).clip(0)
        a=d[:,None]-excess
        assert np.min(a)>=0 and np.max(a)<=255 and (a+d<=256).all()
        r=x[:,None]-c-a
        u=x-c-d
        got=(r!=0).astype('i4')+(u!=0)
        need=(x[:,None]<c).astype('i4')+(x<c)+(total>256+2*c)
        assert np.array_equal(got,need)
        count+=int(got.size)
    return dict(valid_pairs=int(good.sum()),all_pairs=int(good.size),safe_inputs=int((total<=256).sum()),shifts=count)
def benchmark(raw,tag,gold):
    r=load(raw);t=tensors(r)
    ids=r['metadata']['ids'];bs=8 if tag=='qnli' else 6
    assert len(set(ids))==len(ids)
    assert len(ids)==len(t['flag'])
    y=np.asarray([gold[i] for i in ids])
    base=(dec(t['ordinary'])==1)==y
    correct=(dec(t['flag'])==1)==y
    ones=np.ones(len(base))
    result=dict(n=len(y),sha=r['artifact_sha'],correct=int(correct.sum()),initial=int(base.sum()),blocks=(len(y)+bs-1)//bs,
                shift=intervals({'change':(correct.astype(int)-base,ones)},bs)['change'],methods={})
    ref=np.asarray(r['runs']['flag']['times']).sum(1)
    for k,a in t.items():
        seconds=np.asarray(r['runs'][k]['times']).sum(1)
        result['methods'][k]=dict(logits=diff(a,t['flag']),decisions=diff(dec(a),dec(t['flag'])),median=float(np.median(seconds)),ratios=(seconds/ref).tolist())
    for k in {'safe','reflect','shift','widen'}&t.keys():assert result['methods'][k]['logits']==0
    if 'arithmetic'in r:
        result['raw_errors']={k:sum(item[k] for item in r['arithmetic']) for k in ('outputs','ordinary','identity','safe','flag','widen')}
    return result
def isolate():
    cp=load('cpstate/cp-old');cs=load('csisolate/cs-isolated');new=load('cpstate/cp-new')
    p=tensors(cp);s=tensors(cs);n=tensors(new)
    assert cp['metadata']['ids']==cs['ids']==new['metadata']['ids']
    assert all(np.array_equal(p[k],p['flag']) for k in ('widen','identityflag','perm00flag','perm01flag'))
    assert np.array_equal(p['ordinary'],p['identity'])
    for k,raw in cp['calibration'].items():
        if k not in ('protect_one','expose_one'):continue
        origin=p['ordinary' if k=='protect_one' else 'widen'][:36]
        def score(item):
            x=np.asarray(item['logits'],np.float32)
            return (-diff(dec(x),dec(origin)),-float(np.mean((x.astype('d')-origin)**2)),item['node'])
        assert min(raw,key=score)['node']==cp['runs'][k]['selected']
    true=dec(s['exact']);bad=dec(s['clipped'])
    match=true!=bad
    lead=dec(s['lead1']);protect=dec(s['except_lead1'])
    one=np.ones(len(true))
    d=dict(raw=cp['artifact_sha'],cs=cs['artifact_sha'],permutation_hist=[counts(dec(p['perm%02d'%j])) for j in range(16)],
           version_changes={k:diff(dec(n[k]),dec(p[k])) for k in ('ordinary','flag')},node=cs['node'],lead=cs['selection']['column'],
           flag_cut=diff(true,dec(p['flag'])[36:]),damaged_cut=diff(bad,dec(p['expose_one'])),n=len(lead),counts=counts(lead),
           measures=intervals({'match_clip':(match&(lead==bad),match),'restore':(match&(protect==true),match),
                       'new':((~match)&(lead!=true),one),'neutral':(lead==2,one)},6))
    assert d['flag_cut']==d['damaged_cut']==0
    return d,s
def causation(tag,gold,cs=None):
    cu=load('culocal/cu-'+tag);cv=load('cvlocal/cv-'+tag)
    assert cu['ids']==cv['ids'] and cu['tokens']==cv['tokens'] and cu['lead']==cv['lead']==684
    assert cu['control']==cv['control']==2339 and cu['node']==cv['node']==502
    ids=cu['ids'];n=len(ids)
    if tag=='mnli':
        assert sorted(ids)==sorted(sorted(gold,key=lambda i:sha(('CU-mnli/'+str(i)).encode()))[:1024])
    a=tensors(cu);b=tensors(cv)
    for u,v in [('base','base'),('channel','lead'),('layer','layer'),('random','random')]:
        assert np.array_equal(dec(a[u]),dec(b[v]))
    ref=dec(a['base']);alt=dec(a['channel']);m=ref!=alt;one=np.ones(n)
    pairs={'neutral':(alt==2,one),'gain':((alt==2).astype(int)-(ref==2),one),'collapse':(m,one)}
    for label,q,target in [('direct',a['direct'],alt),('scale',a['scale'],ref),('zero',b['lead_zero'],alt),('residue',b['lead_residual'],ref),('mean',b['lead_mean'],ref)]:
        p=dec(q);pairs[label]=(m&(p==target),m);pairs[label+'_new']=((~m)&(p!=ref),one)
    y=np.asarray([gold[i] for i in ids])
    values=dict(n=n,groups=(n+5)//6,cu=cu['artifact_sha'],cv=cv['artifact_sha'],measure=intervals(pairs,6),
                whole_cut=diff(dec(a['whole']),ref),correct={},counts={},transitions={})
    for key,v in {**a,'zero':b['lead_zero'],'residue':b['lead_residual']}.items():
        p=dec(v)
        z=(p==1) if tag=='rte' else p
        values['counts'][key]=counts(p);values['correct'][key]=int((z==y).sum())
        values['transitions'][key]=[counts(p[ref==j]) for j in (0,1,2)]
    if cs:
        values['xeon_amd']=dict(correct=diff(dec(cs['exact']),ref),lead=diff(dec(cs['lead1']),alt),layer=diff(dec(cs['clipped']),dec(a['layer'])))
    return values
if __name__=='__main__':
    report={'arithmetic':arithmetic()}
    gold={t:labels(t) for t in ('rte','qnli','mnli')}
    for raw,tag in [('cfcheck/cfcheck','rte'),('cfkernel/cj-rte','rte'),('cfkernel/cj-qnli','qnli')]:
        report[raw]=benchmark(raw,tag,gold[tag])
        print(raw,report[raw]['initial'],report[raw]['correct'])
    report['cs'],cs=isolate()
    for tag in ('rte','mnli'):
        report[tag]=causation(tag,gold[tag],cs if tag=='rte' else None)
        print(tag,report[tag]['n'],report[tag]['measure']['direct'])
    Path('review_cf.json').write_text(json.dumps(report,indent=2,allow_nan=False))
