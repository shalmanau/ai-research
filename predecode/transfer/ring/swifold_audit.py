"""Re-estimate validation selection, hold-out comparisons and measured throughput."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json,sys
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/swifold')
HSTART=Path(sys.argv[2]) if len(sys.argv)>2 else Path('../data/hstart')
OUT=Path('results/ring/swifold')
FIELDS=('agree','accuracy','nll','kl')
K=(5,6,7,8)
S=np.array([100.,100.,1.,1.])
SIGNS=np.array([1.,1.,-1.,-1.])
CATEGORIES=('projection','compact','branches','reference')
SPECIFIC=('fixed','control','joint','noise','fixed_all','fixed_keep')
BASE=('native','teacher','hstart')
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(v,p):
    with p.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=v[0].keys());wr.writeheader();wr.writerows(v)
def sign_p(x):
    y=x[x!=0];m=int((y>0).sum());n=len(y)
    return min(1.,2*sum(math.comb(n,i) for i in range(min(m,n-m)+1))/2**n)

def audit():
    OUT.mkdir(exist_ok=True,parents=True)
    meta=json.loads((ROOT/'manifest.json').read_text())
    assert meta['fields']==list(FIELDS) and meta['T']==128 and meta['train_rows']==16
    assert meta['model'][2]=='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'
    checks={q.split()[1]:q.split()[4] for q in Path('results/ring/hstart_check.log').read_text().splitlines() if q.startswith('check ')}
    control=(json.loads((HSTART/'manifest.json').read_text()) if (HSTART/'manifest.json').exists() else None)
    if control:
        assert all(control[k]==meta[k] for k in ('fields','T','model','tokenizer_sha','config_sha'))
        assert all(control['corpora'][k]==meta['corpora'][k] for k in ('validation','test','news'))
    scores=read(ROOT/'scores.csv');data={};replay=[];shortlist=[]
    for phase in ('validation','test_extra','news_extra'):
        info=meta['input'][phase]
        n=info['windows']
        assert info['ids_sha']==checks[phase]
        assert n==(6 if phase=='validation' else 48)
        if phase.endswith('_extra'):
            if control:assert info==control['input'][phase]
            labels=np.array(info['clusters']);oid=np.array(info['offsets'])
            assert labels.shape==(n,128)
            seen=set()
            for mask in labels:
                ids=set(mask.tolist())
                assert not ids&seen
                assert len(ids)==1 or phase.startswith('news')
                seen|=ids
        for k in K:
            sel=meta['selection'][str(k)]
            assert set(sel['best'])==set(CATEGORIES)
            assert sel['verify']['native']<1.e-5
            assert max(sel['verify'][f] for f in ('projection','compact','branches','joint','fixed'))<.002
            with np.load(ROOT/f'{phase}-{k}.npz') as file:arr={name:file[name].astype(float) for name in file.files}
            if phase=='validation':
                assert len(arr)==79 and set(arr)==set(BASE)|{'noise'}|set(sel['families'])
                for family in CATEGORIES:
                    values={name:arr[name][:,4:,2].mean() for name,kind in sel['families'].items() if kind==family}
                    chosen=sel['best'][family]
                    assert min(values,key=values.get)==chosen
                    row=sel['selected'][family]
                    assert chosen==f"{row['style']}-{row['i']}-{row['method']}"
                    npars=sum(math.prod(z) for z in row['shapes'].values())
                    assert row['extra_params']==npars
                    if family=='projection':assert npars==8259072
                    shortlist.append(dict(k=k,family=family,selected=chosen,metric=values[chosen],
                                          parameters=npars,training_sec=sel['elapsed']))
                print('selection',k,sel['best'])
            else:
                assert set(arr)==set(BASE)|set(CATEGORIES)|set(SPECIFIC)
                for name in SPECIFIC[:4]:
                    assert sel['selected'][name]['i']==k-2
                for a in ('fixed','control','joint'):
                    for b in CATEGORIES:
                        if sel['selected'][a]==sel['selected'][b]:assert np.array_equal(arr[a],arr[b])
            for key,x in arr.items():
                assert x.shape==(n,127,4) and np.isfinite(x).all()
                assert np.isin(x[:,:,:2],(0.,1.)).all() and (x[:,:,2:]>=-1.e-4).all()
                if key=='teacher':
                    assert (x[:,:,0]==1).all() and (x[:,:,3]==0).all()
                    if k>5:assert np.array_equal(data[phase,5]['teacher'],x)
            group=[q for q in scores if q['split']==phase and int(q['k'])==k]
            assert len(group)==len(arr)*2
            for q in group:
                y=arr[q['method']][:,int(q['start']):int(q['end'])]
                assert int(q['positions'])==y.shape[0]*y.shape[1]
                assert np.allclose(y.mean((0,1))*S,[float(q[j]) for j in FIELDS],rtol=1.e-8)
            if control and k>=7:
                with np.load(HSTART/(phase+'.npz')) as raw:
                    for mode,alt in [('native',f'{k}_native'),('hstart',f'{k}_hstart'),('teacher','10_native')]:
                        x=arr[mode][:,4:,:]
                        y=raw[alt][:,4:,:].astype(float)
                        z=np.abs(x-y)
                        replay.append(dict(split=phase,k=k,method=mode,top1_delta_sum=z[:,:,1].sum(),
                                           agree_delta_sum=z[:,:,0].sum(),nll_max=z[:,:,2].max(),kl_max=z[:,:,3].max(),
                                           nll_mean=z[:,:,2].mean(),kl_mean=z[:,:,3].mean()))
            data[phase,k]=arr
    write(shortlist,OUT/'selection.csv')
    if control:write(replay,OUT/'replay.csv')
    return data

def summarize(data):
    rng=np.random.default_rng(591846)
    rows=[];effects=[]
    pairs=[(a,b) for a in CATEGORIES for b in ('native','hstart','teacher','reference') if a!=b]
    pairs.extend((a,b) for a in ('branches','compact') for b in ('projection',))
    pairs.extend([('fixed','control'),('fixed','noise'),('fixed','fixed_keep'),('fixed','fixed_all'),
                  ('fixed','native'),('fixed','hstart'),('joint','fixed'),('joint','hstart'),('hstart','native')])
    for phase in ('test_extra','news_extra'):
        w=rng.multinomial(48,np.full(48,1/48),size=20000)/48
        for k in K:
            arr=data[phase,k]
            for left,right in ((4,127),(0,127),(4,16),(16,32),(32,64),(64,127)):
                core={name:v[:,left:right].mean(1)*S for name,v in arr.items()}
                for name,x in core.items():
                    row=dict(split=phase,start=left,end=right,k=k,method=name,windows=len(x))
                    row.update(dict(zip(FIELDS,x.mean(0))));rows.append(row)
                for a,b in pairs:
                    x=(core[a]-core[b])*SIGNS
                    bounds=np.quantile(w@x,[.025,.975,.025/8,1-.025/8],axis=0)
                    q=dict(split=phase,start=left,end=right,k=k,left=a,right=b)
                    for j,name in enumerate(FIELDS):
                        q[name+'_gain']=x[:,j].mean()
                        for i,tag in enumerate(('lo','hi','lo8','hi8')):q[name+'_'+tag]=bounds[i,j]
                    q['nll_wins']=int((x[:,2]>0).sum());q['nll_p']=sign_p(x[:,2]);effects.append(q)
                    if left==4 and right==127 and b in ('reference','hstart') and a in CATEGORIES:
                        print(phase,k,a,b,'NLL gain %.5f [%.5f %.5f]'%(q['nll_gain'],q['nll_lo'],q['nll_hi']),
                              'kl %.5f'%q['kl_gain'], 'wins',q['nll_wins'])
    write(rows,OUT/'means.csv');write(effects,OUT/'effects.csv')
    print('verified',len(rows),'performance rows',len(effects),'effects')

def time_summary():
    rows=read(ROOT/'timings.csv')
    out=[]
    for k in K:
        q=[r for r in rows if int(r['k'])==k]
        assert len(q)==49
        def seq(name,field):
            ordered=sorted((r for r in q if r['method']==name),key=lambda x:int(x['trial']))
            assert [int(r['trial']) for r in ordered]==list(range(7))
            assert all(int(r['B'])==2 and int(r['T'])==128 for r in ordered)
            assert all(float(r['total_ms'])>=float(r['hidden_ms'])>0 for r in ordered)
            return np.array([float(r[field]) for r in ordered])
        for method in ('teacher','native','hstart','projection','compact','branches','fixed'):
            summary=dict(k=k,method=method)
            for field in ('hidden_ms','total_ms'):
                values=seq(method,field);teacher=seq('teacher',field)
                q25,mid,q75=np.percentile(values,[25,50,75])
                summary[field]=mid;summary[field+'_q25']=q25;summary[field+'_q75']=q75
                summary[field+'_ratio']=np.median(teacher)/mid
                summary[field+'_paired_ratio']=np.median(teacher/values)
            out.append(summary)
    write(out,OUT/'timing.csv')
if __name__=='__main__':summarize(audit());time_summary()
