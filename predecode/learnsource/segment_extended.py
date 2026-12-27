"""Fair one-pass adaptation against conditional frequency tables, fitted on English validation only."""
from segment_model import *
from posterior_update import estimate
from ngram import data_priors
import csv

SOURCE_SIZES={'local':128,'corpus':1280}
RATES=(0.,.025,.05,.10,.15,.20,.30,.45,.60,.75,.90,1.)

def choose_frequency(dev,seed,folder):
    rows=[];best={}
    for key,n in SOURCE_SIZES.items():
        trial=[]
        for (k,d),counts in data_priors('dev',n).items():
            for i,inv in enumerate(POWERS):
                term=dev['temp'][:,:,i].numpy()
                for rate in RATES:
                    nll=float(-np.log((1.-rate)*term+rate*counts).mean())
                    trial.append(dict(table=key,n=n,order=k,discount=d,power=i,inv=inv,rate=rate,nll=nll))
        best[key]=min(trial,key=lambda r:r['nll'])
        rows.extend(trial)
        print('conditional frequencies',seed,key,best[key],flush=True)
    with (folder/f'ngram-grid-{seed}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    return best

def attach_frequency(part,data,chosen):
    for key,n in SOURCE_SIZES.items():
        config=chosen[key]
        options=data_priors(part,n)
        data[key]=t.from_numpy(options[config['order'],config['discount']])
        assert data[key].shape==data['y'].shape
        del options

def train_extra(train,chosen,models,records,seed,fit,bg,plans):
    for key in SOURCE_SIZES:
        use=chosen[key]
        s=bg(train,use)
        items=[('full-post-hybrid','hybrid','full',None),('full-adam-hybrid','hybrid','full',.08),
               ('full-residual-dual','residual-dual','full',.035)]
        if key=='local':
            items+=[('tiny-post-token','token','tiny',None),('tiny-post-hybrid','hybrid','tiny',None),
                    ('tiny-diag-hybrid','hybrid','tiny',None),('tiny-adam08-hybrid','hybrid','tiny',.08),
                    ('tiny-adam20-hybrid','hybrid','tiny',.2),('tiny-adam40-hybrid','hybrid','tiny',.4),
                    ('tiny-residual-dual','residual-dual','tiny',.035),
                    ('tiny-residual10-dual','residual-dual','tiny',.10),
                    ('tiny-residual-hybrid','residual-hybrid','tiny',.035)]
        else:items.append(('full-residual-hybrid','residual-hybrid','full',.035))
        for label,mode,budget,rate in items:
            name=key+'-'+label
            n,steps=plans[budget]
            if rate is None:
                model,report=estimate(train,s,mode,budget,seed,n,steps,16,'-diag-' in label)
            else:model,report=fit(train,use,mode,budget,seed,rate)
            report.update(table=key,prior_windows=SOURCE_SIZES[key])
            assert report['order']==records[budget+'-token']['order']
            models[name]=model;records[name]=report
