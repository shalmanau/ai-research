"""CV. Compare an all-zero synthetic signal and a centered correction against actual saturation."""
from intsafe.tables import labels,save,read,np,sha,pred,interval
from intsafe.mediate_eval import gold_mnli,rates
import sys
def local(folder='data/cvlocal'):
    rows=[];items=[];schedules=[]
    for tag in ('rte','mnli'):
        raw=read(folder+'/cv-'+tag+'.json.gz')
        base=read('data/culocal/cu-'+tag+'.json.gz')
        assert raw['complete'] and base['complete']
        for k in ('tokens','sha','lead','control','ids','host'):assert base[k]==raw[k]
        print(tag,raw['ranks']['envelope'])
        n=len(raw['ids'])
        x={k:np.asarray(u,np.float32) for k,u in raw['outputs'].items()}
        assert len(x)==13
        for k,u in x.items():
            assert u.shape==(n,3) and np.isfinite(u).all() and sha(u.astype('<f4').tobytes())==raw['hashes'][k]
        for k,old in [('base','base'),('lead','channel'),('random','random'),('layer','layer')]:
            before=np.asarray(base['outputs'][old],np.float32)
            print('previous',k,'logits',np.count_nonzero(before-x[k]),'classes',np.count_nonzero(pred(before)!=pred(x[k])))
            assert np.count_nonzero(pred(before)!=pred(x[k]))==0
        z=raw['tests'];print('origin',min(b['z'] for b in z),max(b['z'] for b in z))
        assert sum(b['n'] for b in z)==n
        labels_=labels('rte') if tag=='rte' else gold_mnli()
        truth=np.asarray([labels_[i] for i in raw['ids']])
        for k,v in raw['ranks'].items():items.append(dict(dataset=tag,stat=k,**v))
        ref=pred(x['base'])
        for key in ('lead','layer','random'):
            target=pred(x[key]);change=target!=ref
            m=int(change.sum())
            total=sum(b[key]['total'] for b in z)
            residual=sum(b[key]['removed'] for b in z)
            mean=sum(b[key]['mean'] for b in z)
            for i,b in enumerate(z):schedules.append(dict(dataset=tag,which=key,batch=i,zero=b['z'],**b[key]))
            print('signal',key,'error',total,'residual',residual/max(total,1.e-10),'mean',mean/max(total,1.e-10))
            for variant in ('base',key,key+'_zero',key+'_residual',key+'_mean'):
                v=pred(x[variant]);h=rates(v)
                correct=int(np.sum(((v==1) if tag=='rte' else v)==truth))
                entry=dict(dataset=tag,which=key,variant=variant,n=n,contradiction=h[0],entailment=h[1],neutral=h[2],
                    correct=correct,changed=m,restore=int((change&(v==ref)).sum()),reproduce=int((change&(v==target)).sum()),
                    new=int((~change&(v!=ref)).sum()),vs_control=int((v!=ref).sum()),vs_raw=int((v!=target).sum()),
                    relative_l1=(residual/total if total else None),relative_oracle=(mean/total if total else None))
                rows.append(entry)
                print('%21s'%variant,h,correct,'reproduce',entry['reproduce'],'restore',entry['restore'],'new',entry['new'])
            print(key,'pass',m>0 and rows[-3]['reproduce']>=.9*m and rows[-2]['restore']>=.9*m)
    save('cv-zero',rows);save('cv-ranks',items);save('cv-by-batch',schedules)
def remote(folder='data/cvzero',extra='data/czmain'):
    from intsafe.tables import overall
    import json
    from pathlib import Path
    result=[]
    info=json.loads(Path(folder+'/cv-probe.json').read_text())
    for test in info['tests']:
        print('probe',test['k'],test['n'],test['mode'],test['wrong'],test['cells'])
    for tag in ('rte','qnli','deberta'):
        path=folder+'/cv-'+tag+'.json.gz'
        if not Path(path).exists() and tag=='deberta':path=extra+'/cv-deberta.json.gz'
        if not Path(path).exists():continue
        d=read(path);assert d['complete']
        overall(path,'cv-'+tag)
        logits={k:np.asarray(r['logits'],np.float32) for k,r in d['runs'].items()}
        exact=logits['flag']
        assert np.array_equal(exact,logits['unsigned'])
        each={k:(pred(x)!=pred(exact)) for k,x in logits.items()}
        for k in ['control','subtract','ordinary','unsigned','flag']:
            ratio=np.asarray(d['runs'][k]['times']).sum(1)/np.asarray(d['runs']['flag']['times']).sum(1)
            err=each[k];own=each['ordinary'];start=int(own.sum())
            different=int(np.sum(pred(logits[k])!=pred(logits['ordinary'])))
            r=dict(dataset=tag,mode=k,n=len(err),base=start,remaining=int(err.sum()),new=int((err&~own).sum()),
                fixed=int((own&~err).sum()),removed=1-int(err.sum())/start if start else None,
                change_from_ordinary=different,relative_to_flag=float(np.mean(ratio)),weight_nodes=d['runs'][k]['design'].get('mats',''))
            result.append(r)
            print(k,r['base'],r['remaining'],r['new'],r['fixed'],r['removed'],round(r['relative_to_flag'],3))
    save('cv-host',result)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='remote':remote(*sys.argv[2:])
    else:local(*sys.argv[1:])
