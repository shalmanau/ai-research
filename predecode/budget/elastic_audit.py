"""Independent paired statistics for mixed step counts. The resampling unit is always a document."""
import numpy as np,csv,hashlib,sys,json
from pathlib import Path
ROOT=Path('reports/budget/elastic')
SEEDS=[21713,5711,8849]
METRICS=['nll','accuracy','agreement','kl','tv','native_kl','teacher_nll','native_nll']
def save(tag,rows):
    with open('results/bi-'+tag+'.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def read(file):
    with np.load(file) as s:z={k:v for k,v in s.items()}
    T=128
    layout=str(z['layout']);arm=str(z['arm']);domain=str(z['domain']);seed=int(z['seed'])
    n=128 if arm=='scale-mix' and domain=='story' else 64
    meta=json.loads((ROOT/(domain+'.json')).read_text())
    assert len(set(meta['texts']))==len(meta['texts'])>=n and arm in ['scale-mix','fixed-6','free-mix']
    assert seed in SEEDS and file.stem==f'{arm}-{seed}-{domain}-{layout}'
    if n==len(meta['texts']):assert z['digest']==meta['inputs']
    assert hashlib.sha256(Path('budget/stories4096.json').read_bytes()).hexdigest()==meta['tokenizer']
    levels={'alternate':[3,9]*64,'suffix':[3]*96+[9]*32,'reverse':[9]*96+[3]*32}[layout]
    numbers=[levels[0]]+levels
    assert list(z['levels'])==numbers and len(set(z['methods']))==len(z['methods'])
    assert list(z['metrics'])==METRICS and list(z['parts'])==['all','cheap','dear','suffix']
    values=z['values'].astype(float)
    assert values.shape==(len(z['methods']),n,4,8) and np.isfinite(values).all()
    assert values.min()>-5.e-6 and values[:,:,:,[1,2,4]].max()<=1.00001
    a=levels.count(3)/T
    assert np.abs(values[:,:,0]-a*values[:,:,1]-(1.-a)*values[:,:,2]).max()<3.e-6
    if layout!='alternate':
        assert np.allclose(values[:,:,3],values[:,:,2 if layout=='suffix' else 1])
    series=dict(zip(z['methods'],values))
    target=series['target']
    assert np.max(abs(target[...,3:5]))<.00001 and np.min(target[...,2])==1
    assert np.max(abs(target[...,0]-target[...,6]))<2.e-6
    assert np.max(abs(series['constant-6'][...,0]-target[...,7]))<2.e-6
    if arm=='fixed-6':assert np.max(abs(series['constant-6']-target))<2.e-6
    mean=np.mean(numbers);k=int(mean)
    blend=(k+1-mean)*series[f'constant-{k}']+(mean-k)*series[f'constant-{k+1}']
    assert np.max(abs(blend-series['same-price']))<3.e-6
    assert np.all(z['events'][np.isin(z['methods'],['clip:1','sync:1'])]==9)
    return (arm,domain,layout),seed,series,str(z['digest']),sum(numbers),dict(zip(z['methods'],map(int,z['events'])))

def run(early=False):
    inventory={};totals=[];primary=[];obs=[];details=[];hashes={}
    for file in sorted((ROOT/'study').glob('*.npz')):
        group,seed,series,digest,count,events=read(file)
        arm,domain,layout=group
        m=series['target'].shape[0]
        if (domain,m) in hashes:assert digest==hashes[domain,m]
        hashes[domain,m]=digest
        assert seed not in inventory.setdefault(group,{})
        inventory[group][seed]=series
        rec=dict(arm=arm,domain=domain,layout=layout,seed=seed,documents=m,updates=count)
        for label,x in series.items():
            for j,part in enumerate(['all','cheap','dear','suffix']):
                avg=x[:,j].mean(0)
                totals.append(dict(**rec,method=label,part=part,waves=events[label],**dict(zip(METRICS,avg))))
    if not early:assert len(inventory)==12 and sum(map(len,inventory.values()))==36
    for (arm,domain,layout),bundle in inventory.items():
        key=dict(arm=arm,domain=domain,layout=layout)
        if not early:assert set(bundle)==set(SEEDS)
        index=0 if layout=='alternate' else 3
        records=[]
        for seed in list(bundle)+['average']:
            table=bundle[seed] if seed!='average' else {k:np.mean([v[k] for v in bundle.values()],axis=0) for k in next(iter(bundle.values()))}
            entry=lambda k:table[k][:,index]
            wanted='sync:1' if arm=='scale-mix' else 'sync:0'
            old='clip:1' if arm=='scale-mix' else 'clip:0'
            target=entry('target')
            fast,base=entry(wanted),entry(old)
            a,b=fast[:,3].mean(),base[:,3].mean()
            avg=fast.mean(0)
            diff=(fast-target).mean(0)
            records.append(dict(**key,seed=seed,n=len(base),initial=b,kl=a,rel=1.-a/b,improved=int((fast[:,3]<base[:,3]).sum()),
                nll_delta=diff[0],acc_delta=100.*diff[1],same_price_kl=entry('same-price')[:,3].mean(),
                same_price_nll_delta=(fast-entry('same-price'))[:,0].mean(),same_price_acc_delta=100*(fast-entry('same-price'))[:,1].mean(),
                passes=int((a<=.03 and 1.-a/b>=.25) if layout=='alternate' else (a<=.015 and diff[0]<.03))))
        obs.extend(records)
        if early and len(bundle)!=3:continue
        n=len(fast)
        weights=np.random.default_rng(535417).multinomial(n,[1/n]*n,30000).astype(float)/n
        cuts=[.025/3,.025,.975,1-.025/3]

        def result(q,val,sim,cut,up):
            s,l,h,r=np.quantile(sim,cuts)
            return dict(**key,measure=q,mean=val,low=l,high=h,lower_joint=s,upper_joint=r,goal=cut,
                limit='upper' if up else 'lower',passed=int(r<=cut if up else s>=cut))
        primary.extend([result('kl',a,weights@fast[:,3],.03 if layout=='alternate' else .015,True),
                        result('relative',1.-a/b,1.-(weights@fast[:,3])/(weights@base[:,3]),.25 if layout=='alternate' else 0.,False),
                        result('nll_penalty',diff[0],weights@(fast-target)[:,0],.03,True)])
        for label in table:
            if label==wanted:continue
            u=fast-entry(label)
            for i,metric in enumerate(METRICS[:5]):
                v=u[:,i]*(100 if i in (1,2) else 1)
                s,l,h,r=np.quantile(weights@v,cuts)
                details.append(dict(**key,method=wanted,reference=label,metric=metric,delta=v.mean(),lo=l,hi=h,low3=s,high3=r))
    print('audited BI',len(totals),'cell summaries',len(inventory),'groups',sum(map(len,inventory.values())),'files',flush=True)
    for r in obs:
        if r['seed']=='average':
            print(r['arm'],r['domain'],r['layout'],'KL, relative, nll penalty, acc delta, sameprice nll delta',
                 np.round([r[k] for k in ('kl','rel','nll_delta','acc_delta','same_price_nll_delta')],6),flush=True)
    if early:
        for record in primary:
            print(record['domain'],record['layout'],record['measure'],np.round([record[x] for x in ('mean','lower_joint','upper_joint','passed')],6))
    if not early:
        save('values',totals);save('seeds',obs);save('tests',primary);save('comparisons',details)
if __name__=='__main__':run('partial' in sys.argv)
