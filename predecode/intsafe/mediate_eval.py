"""Independent attribution and cross-corpus evaluation. Only label access for CU."""
from pathlib import Path
import math,sys,hashlib,urllib.request
from intsafe.tables import labels,save,read,np,sha,pred,interval
MNLI_URL='https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/validation_matched-00000-of-00001.parquet'
def gold_mnli():
    import pyarrow as pa,pyarrow.parquet as pq
    path=Path('cache/cq/mnli.pq')
    if path.exists():b=path.read_bytes()
    else:
        with urllib.request.urlopen(MNLI_URL,timeout=60) as f:b=f.read()
    assert sha(b)=='7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421'
    tab=pq.ParquetFile(pa.BufferReader(b)).read(columns=['idx','label'],use_threads=False)
    assert b'"entailment", "neutral", "contradiction"' in tab.schema.metadata[b'huggingface']
    items=sorted(tab.to_pylist(),key=lambda z:sha(('CU-mnli/'+str(z['idx'])).encode()))[:1024]
    return {i['idx']:(1,2,0)[i['label']] for i in items}
def rates(x):
    return [int(z) for z in np.bincount(x,minlength=3)]
def wilson(a,n):
    if n==0:return (None,None)
    z=1.959963984540054;p=a/n
    v=1+z*z/n
    adj=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    b=p+z*z/(2*n)
    return (b-adj)/v,(b+adj)/v
def main(folder='data/cumeasure',name='xeon'):
    cs=read('data/csisolate/cs-isolated.json.gz')
    overall=[];all_batch=[]
    for tag in ('rte','mnli'):
        raw=read(folder+'/cu-'+tag+'.json.gz')
        x={k:np.asarray(v,np.float32) for k,v in raw['outputs'].items()}
        ids=raw['ids'];t=raw['tests'];n=len(ids)
        assert raw['complete'] and len(set(ids))==n==dict(rte=241,mnli=1024)[tag]
        assert raw['sha']==cs['sha'] and raw['version']==cs['version']
        assert raw['lead']==cs['selection']['column']==684 and raw['control']==2339 and raw['node']==502
        assert all(m.shape==(n,3) and np.isfinite(m).all() and sha(m.astype('<f4').tobytes())==raw['hashes'][k] for k,m in x.items())
        assert sum(z['rows'] for z in t)==n and len(t)==math.ceil(n/6)
        for i,z in enumerate(t):
            all_batch.append(dict(dataset=tag,batch=i,**z))
        print(tag,n,raw['host']['model'],'standard signed differences',sum(v['standard_avx2'] for v in t),
              'vs manual',sum(v['saturation'] for v in t))
        print('whole vs cut',int(np.count_nonzero(x['base']-x['whole'])),'classes',int((pred(x['base'])!=pred(x['whole'])).sum()),
             'max',float(abs(x['base']-x['whole']).max()))
        if tag=='rte':
            assert cs['ids'][36:]==ids
            for key,prev in [('channel','lead1'),('random','random0x1'),('layer','clipped'),('base','exact')]:
                ref=np.asarray(cs['outputs'][prev],np.float32)
                print(key,'vs CS class',int((pred(x[key])!=pred(ref)).sum()),'logits',np.count_nonzero(x[key]-ref))
            gold=labels(tag)
            def classify(a):return (a==1).astype(int)
        else:
            gold=gold_mnli();assert set(gold)==set(ids)
            def classify(a):return a
        correct=np.asarray([gold[i] for i in ids])
        ref=pred(x['base']);target=pred(x['channel'])
        keep=ref!=target;same=~keep
        g=int(keep.sum())
        print('affected',g,'curves of neutral decision, on changed examples fraction matching channel vs restoring exact:')
        group=[]
        for k,r in x.items():
            w=pred(r);truth=classify(w)
            h=rates(w)
            ok=(truth==correct)
            nu=100*((w==2).astype(int)-(ref==2).astype(int))
            conf=interval(nu)
            recov=int((keep&(w==ref)).sum());repro=int((keep&(w==target)).sum());other=g-recov-repro
            fresh=int((same&(w!=ref)).sum())
            entry=dict(dataset=tag,mode=k,n=n,contradiction=h[0],entailment=h[1],neutral=h[2],
                    true_entailment=int(sum((w==1)&(correct==1))),false_entailment=int(sum((w==1)&(correct!=1))),
                    missed_entailment=int(sum((w!=1)&(correct==1))),correct=int(ok.sum()),neutral_gain=nu.mean(),
                    gain_lo=conf[0],gain_hi=conf[1],diff_base=int((w!=ref).sum()),diff_channel=int((w!=target).sum()),
                    changed=g,restore=recov,reproduce=repro,other=other,new=fresh)
            overall.append(entry)
            group.append(entry)
            print('%10s'%k,h,int(ok.sum()),repro,recov,'other',other,'new',fresh)
        r={a['mode']:a for a in group}
        for u,v in [('direct','scale'),('scale','direct')]:
            print('driver',u,r[u]['reproduce']/g,'prop',v,r[v]['restore']/g,'criteria',
                  r[u]['reproduce']>=.90*g and r[v]['restore']>=.90*g)
        q=r['channel']
        print('neutral',q['neutral']/n,'Wilson',wilson(q['neutral'],n),'gain',q['neutral_gain'],
              'threshold',q['neutral']>=.9*n and q['neutral_gain']>=40)
        ratios=np.asarray([rec['step1']/rec['step0'] for rec in t])
        print('step ratio',np.round(np.percentile(ratios,[0,50,100]),4),
              'norm R/A',math.sqrt(sum(o['scale_sq'] for o in t)/sum(o['direct_sq'] for o in t)))
    save('cu-'+name,overall);save('cu-'+name+'-batches',all_batch)
if __name__=='__main__':main(*sys.argv[1:])
