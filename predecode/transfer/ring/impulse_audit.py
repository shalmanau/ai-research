"""Reproduce the shortlist winner, resample documents and separate direct from mediated effects."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,csv,hashlib,sys,json
import numpy as np
ROOT=Path('results/ring/impulse')
SEEDS=(711043,711044,711045)
MODELS=('muon','lee','lee4')
FIELDS=('kl','nll','accuracy','agree')
S=np.array([1.,1.,100.,100.])
GAIN=np.array([-1.,-1.,1.,1.])
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def write(rows,path):
    with path.open('w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def sign_p(x):
    y=x[x!=0];m=int((y>0).sum());n=len(y)
    return min(1.,2*sum(math.comb(n,i) for i in range(min(m,n-m)+1))/2**n)
def stat(y):
    q=np.quantile(y,[.025,.975,.025/6,1-.025/6])
    return dict(zip(('lo','hi','lo6','hi6'),q))
def winner(tag):
    rows=[]
    for seed in SEEDS:
        path=ROOT/tag/str(seed)
        info=json.loads((path/'choice.json').read_text())
        s=read(path/'scores.csv');addresses=read(path/'addresses.csv')
        assert info['seed']==seed and info['model']==tag
        ids=np.random.default_rng(seed).choice(128000 if tag=='muon' else 50256,6,replace=False)
        assert info['ids']==ids.tolist()
        assert len(addresses)==info['addresses']<=8*info['J']
        assert len(s)==info['probes']<=14*len(addresses)
        for file,value in info['raw'].items():assert sha(path/file)==value
        seen=set()
        for case in s:
            ids=tuple(case[x] for x in ('j','row','col','after'))
            assert ids not in seen;seen.add(ids)
            addr=addresses[int(case['address'])]
            assert all(addr[k]==case[k] for k in ('j','row','col','before','method'))
            val=float(case['before'])+int(case['sign'])*min(float(addr['cap']),2.**int(case['power'])*float(addr['scale']))
            # Independent IEEE round-to-nearest-even of finite normal FP32 values.
            u=int(np.float32(val).view(np.uint32))
            v=np.uint32((u+32767+((u>>16)&1))&0xffff0000).view(np.float32)
            assert float(v)==float(case['after'])
            score=np.array([float(case[f'id{j}']) for j in range(6)])
            assert np.isclose(score.mean(),float(case['score']),rtol=2.e-6)
            assert np.isclose(float(case['early'])+float(case['signal']),float(case['score']),rtol=2.e-6)
        top=min(s,key=lambda r:float(r['score']))
        if info['selected']:
            assert all(float(top[k])==v for k,v in info['selected'].items())
            assert info['score']==float(top['score'])<1 and info['checked_undo']
            assert abs(info['score']-info['direct'])<.01
        else:assert float(top['score'])>=1
        rows.append(dict(model=tag,seed=seed,addresses=len(addresses),probes=len(s),
                         **{k:top[k] for k in ('j','row','col','method','before','after','score','power')},
                         selected=int(info['selected'] is not None),direct=info['direct'],time=info['elapsed']))
    return rows

def audit(tag):
    path=ROOT/tag
    info=json.loads((path/'eval.json').read_text())
    assert info['model']==tag and info['metrics']==list(FIELDS)
    assert info['checks']['all_checks'] and info['checks']['one_weight']==1
    assert len({int(x['article']) for x in info['source']['articles']})==24
    assert min(x['article'] for x in info['source']['articles'])>=100
    selected=json.loads((path/str(SEEDS[0])/'choice.json').read_text())['selected']
    assert all(selected==info['cases'][k] for k in ('chosen','first','other'))
    sums=[];effects=[];dynamics=[];responses=[]
    for split,n in [('noise',16),('wiki',24)]:
        rng=np.random.default_rng(86455+n)
        weights=rng.multinomial(n,np.full(n,1/n),size=20000)/n
        with np.load(path/f'{split}.npz') as f:
            names=f['methods'].tolist();scores=f['scores'].astype(float);probes=f['probes'].astype(float)
        if tag=='muon' and split=='noise' and (path/'initial-layout.npz').exists():
            with np.load(path/'initial-layout.npz') as prev:
                assert names==prev['methods'].tolist()
                delta=np.abs(scores[:,:4]-prev['scores'])
                assert (delta[:,:, :,2:]==0).all() and np.array_equal(probes[:4],prev['probe'])
                assert delta.max()<.0002
                write([dict(field=field,max=delta[...,j].max(),rms=np.mean(delta[...,j]**2)**.5,
                            count=delta[...,j].size) for j,field in enumerate(FIELDS)],path/'layout.csv')
        assert names==info['methods'] and len(names)==len(set(names))
        assert scores.shape==(len(names),n,43,4) and np.isfinite(scores).all()
        assert np.isin(scores[...,2:],(0,1)).all() and scores[...,0].min()>-.0001
        assert probes.shape==(n,10 if tag=='muon' else 8 if tag=='lee' else 4,48,6)
        assert np.allclose(probes[...,3],probes[...,0]*probes[...,1]*(selected['after']-selected['before']),rtol=1.e-5)
        assert (probes[...,4:]>=0).all()
        for i in range(probes.shape[1]):
            r=dict(model=tag,split=split,step=i)
            for s,l in (('first',slice(None,1)),('others',slice(1,None))):
                p=probes[:,i,l].reshape(-1,6)
                for f,z in enumerate(info['probe']):
                    r[z+'_'+s]=np.sqrt(np.mean(np.square(p[:,f])))
                r['median_rel_'+s]=np.median(p[:,5])
                r['p99_rel_'+s]=np.quantile(p[:,5],.99)
            r['rms_ratio']=r['delta_norm_first']/max(r['delta_norm_others'],1.e-20)
            dynamics.append(r)
        for left,right in ((4,47),(4,16),(16,32),(32,47)):
            raw={name:v[:,left-4:right-4].mean(1)*S for name,v in zip(names,scores)}
            key=dict(model=tag,split=split,left=left,right=right)
            for name,x in raw.items():
                sums.append(dict(**key,method=name,groups=n,positions=n*(right-left),
                                 **dict(zip(FIELDS,x.mean(0)))))
            ordinary=raw['ordinary'];ch=raw['chosen']
            for name,base in [('ordinary','chosen'),('advance','chosen'),('first','chosen'),('other','chosen'),
                              ('opposite','chosen'),('next_col','chosen'),('next_row','chosen'),('known','chosen'),
                              ('ordinary','advance'),('ordinary','first'),('ordinary','other'),('teacher','deep'),
                              ('ordinary','known'),('ordinary','replica2'),('ordinary','replica3')]:
                if name not in raw or base not in raw:continue
                delta=(raw[base]-raw[name])*GAIN
                for j,metric in enumerate(FIELDS):
                    x=delta[:,j]
                    effects.append(dict(**key,method=base,reference=name,metric=metric,gain=x.mean(),**stat(weights@x),
                                        wins=int((x>0).sum()),ties=int((x==0).sum()),p_sign=sign_p(x)))
            # A, F, O denote KL gains of the corresponding edits, I=A-F-O is the interaction.
            d=ordinary[:,0];all_=d-ch[:,0];first=d-raw['first'][:,0];other=d-raw['other'][:,0]
            tests=[('all',all_,None),('first',first,None),('other',other,None),
                   ('interaction',all_-first-other,None),('fraction_removed',all_,d),
                   ('first_above_80pct',first-.8*all_,None),('other_below_20pct',.2*all_-other,None)]
            if all_.mean()>0:tests.extend([('first_share',first,all_),('other_share',other,all_)])
            for name,x,y in tests:
                if y is None:
                    val=x.mean();z=weights@x;invalid=0
                else:
                    val=x.mean()/y.mean();den=weights@y;invalid=int((den<=0).sum())
                    z=(weights@x)[den>0]/den[den>0]
                bounds=stat(z) if invalid==0 else {q:float('nan') for q in ('lo','hi','lo6','hi6')}
                responses.append(dict(**key,metric=name,value=val,**bounds,invalid=invalid))
            if left==4 and right==47:
                print(tag,split,'KL ordinary/chosen/advance',np.round([raw[k][:,0].mean() for k in ('ordinary','chosen','advance')],5),
                      'fraction',round(all_.mean()/d.mean(),4),'NLL improvement',round((ordinary-ch)[:,1].mean(),5),
                      'accuracy',round((ch-ordinary)[:,2].mean(),3),'gains F O I',
                      np.round([e.mean() for e in (first,other,all_-first-other)],5))
    return sums,effects,dynamics,responses

def main(tags):
    for line in (ROOT/'choices.sha256').read_text().splitlines():
        value,p=line.split();assert sha(Path(p))==value
    rows=sum([winner(tag) for tag in MODELS],[])
    write(rows,ROOT/'selection.csv')
    all_data=[]
    for tag in tags:
        if any(r['seed']==SEEDS[0] and r['model']==tag and r['selected'] for r in rows):
            all_data.append(audit(tag))
    for label,group in zip(('means','effects','dynamics','responses'),zip(*all_data)):
        write(sum(group,[]),ROOT/f'{label}.csv')
    print('audited',len(rows),'choices for',tags)
if __name__=='__main__':main(sys.argv[1:] or MODELS)

