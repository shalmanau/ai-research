"""Audit six preregistered tests per corpus for the one BF16 chosen on validation.
Use linear contrasts, no bootstrap division by a near-zero experimental effect.
"""
from knob_analysis import read,save,Path,json,np,sys
def examine(folder,smoke=False,B=100000):
    table=[];test=[];controls=[];curves=[]
    with open(folder/'plan.json') as f:rules=json.load(f)
    policy=json.load(open('reports/native/knob-extra/plan.json'))
    assert rules['az']==policy['grid-24.0']
    assert rules['ax-balanced']==policy['balanced'] and rules['ax-feedback']==policy['feedback']
    assert rules['az']['before']==.49609375 and rules['az']['after']==-24.
    factors=np.array([1.,1.,-1.,-1.])
    for seed,tag in enumerate(['test'] if smoke else ['book','test','news']):
        scores,n,t=read(folder,tag,smoke)
        V={k:v*factors for k,v in scores.items()}
        W=np.random.default_rng(69279+seed).multinomial(n,[1/n]*n,B).astype('d')/n
        levels=[.025/18,.025,.975,1-.025/18]
        def contrast(v):
            lo,lc,hc,hi=np.quantile(W@v,levels)
            return dict(mean=v.mean(),low=lc,high=hc,simlow=lo,simhigh=hi,
                    wins=int((v>0).sum()),loss=int((v<0).sum()))
        raw=V['raw@8'];az=V['az@8'];aa=V['head@8']
        total=az-raw;first=V['az-first@8']-raw;rest=V['az-other@8']-raw
        def add(category,key,v,unit,cut,report):
            result=contrast(v)
            items=dict(domain=tag,sequences=n,tokens=n*t,key=key,unit=unit,display=report,
                       cut=cut,**result,nominal=int(result['mean']>=0),passed=int(result['simlow']>=0))
            category.append(items)
        add(test,'share_kl',total[:,3]+(2/3)*raw[:,3],'fraction',2/3,-total[:,3].mean()/raw[:,3].mean())
        add(test,'nll_gain',total[:,2],'nat',0,total[:,2].mean())
        add(test,'acc_gain',total[:,1],'points',0,total[:,1].mean())
        add(test,'vs_head_kl',az[:,3]-aa[:,3]+.05,'nat_excess_max',.05,(aa-az)[:,3].mean())
        if not smoke:assert total[:,3].mean()>0
        add(test,'sender_share',first[:,3]-.8*total[:,3],'fraction',.8,first[:,3].mean()/total[:,3].mean())
        add(test,'other_share',.2*total[:,3]-rest[:,3],'fraction_max',.2,rest[:,3].mean()/total[:,3].mean())
        for method in ('raw@10','raw@9','raw@8','head@8','pulse@8','ax-balanced@8','ax-feedback@8',
                       'az-first@8','az-other@8','az-left@8','az-right@8','az-previous@8','az-following@8',
                       'az-mirror@8',*(f'az-random{i}@8' for i in range(5))):
            v=az-V[method]
            for m,name in enumerate(('agree','accuracy','nll','kl')):
                controls.append(dict(domain=tag,az_minus_control=method,metric=name,**contrast(v[:,m])))
        for key in ('raw','az'):
            panel=np.stack([scores[f'{key}@{k}'] for k in range(7,13)],1)
            for m,name in enumerate(('agree','accuracy','nll','kl')):
                vals=panel[:,:,m]*factors[m]
                opt=np.argmax(vals.mean(0))
                rep=np.argmax(W@vals,axis=1)
                row=dict(domain=tag,method=key,metric=name,opt=opt+7,p_opt=np.mean(rep==opt),
                         **{'k'+str(k+7):v*factors[m] for k,v in enumerate(vals.mean(0))})
                curves.append(row)
        # Reproduce the selection from the validation scan, independent of all outcome rows.
        for meth in scores:
            z=scores[meth].mean(0)
            a,b,c,d=z
            table.append(dict(domain=tag,method=meth,agree=a,accuracy=b,nll=c,kl=d,ppl=np.exp(c)))
        print(tag,[(x['key'],round(x['display'],5),x['passed']) for x in test if x['domain']==tag],flush=True)
    assert len(test)==(6 if smoke else 18)
    if not smoke:
        for name,rows in [('targets',test),('controls',controls),('depth',curves),('values',table)]:
            save(rows,'results/az-'+name+'.csv')
        print('simultaneous',sum(x['passed'] for x in test),'of 18')
def validate():
    import csv
    root=Path('reports/native/knob-extra')
    with open(root/'pilot8.csv') as f:rows=list(csv.DictReader(f))[2:]
    key=list(json.load(open(root/'plan.json')))
    m=min(range(len(rows)),key=lambda i:float(rows[i]['kl']))
    assert key[m]=='grid-24.0'
    series=[r for r,k in zip(rows,key) if k.startswith('grid-')]
    assert len(series)==11
    print('recorded choices',len(series),len(rows),'best',key[m],flush=True)
if __name__=='__main__':
    validate()
    examine(Path('reports/native/knob-smoke'),True,1000) if 'smoke' in sys.argv else examine(Path('data/knobtwo'))
