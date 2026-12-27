"""Aggregate evaluation and issue-day block uncertainty for the E4 protocol."""
from pathlib import Path
import argparse, json

import numpy as np
import pandas as pd

from .weather_data import COUNTRIES,SPLITS,DATES
from .weather_solver import required
from .weather_eval import H,K

METHODS=['raw','mid','adj_mid','full_entropy','adj_entropy','iid']
COST=['fixed','fixed_trim','active','active_trim','first','action','basic','extra']
QUALITY=['clique_width','clique_invariant','window_width','window_invariant','width','invariant','adj_width','elem_width','best_width','stage_width',
         'adj_invariant','elem_invariant','best_invariant','stage_invariant',
         'cap_width','cap_invariant','cap1_width','cap1_invariant','mixed','raw']
TOTALS=['total','resolved','more_than_best','point','available','rounds','rounds_action']


def stats(df):
    for key in ['window','clique']:
        df[key+'_width']=df.stage_hi-df[key]
        df[key+'_invariant']=(df[key]>=.2-1.e-8)|(df.stage_hi<.2-1.e-8)
    return df.assign(total=1,resolved=df.invariant.astype(float),more_than_best=(df.invariant&~df.best_invariant),
                     point=df.width<1e-8,available=df.actual.notna(),
                     rounds=(df['first']>0).astype(int)+df.extra,
                     rounds_action=(df['first']>0).astype(int)+(df.action>df['first']).astype(int))


def contrast(t):
    den=t['invariant']
    out={'retained':t['stage_invariant']/np.where(den>1e-10,den,np.nan)}

    for col in ['adj','elem','best','stage','cap','cap1']:
        den=t[col+'_width']
        out[col+'_improvement']=1.-t['width']/np.where(den>1e-10,den,np.nan)
        out[col+'_abs']=den-t['width']
    for col in ['active_trim','action','basic']:
        for base in ['fixed','fixed_trim']:
            den=t[base]
            out[col+'_vs_'+base]=1.-t[col]/np.where(den>1e-10,den,np.nan)
    return out


def describe(df):
    if not len(df):return dict(n=0)
    means=df[QUALITY+COST+TOTALS].mean().to_dict()
    return dict(n=len(df),obs=int(df.actual.notna().sum()),checks=int(df.checked.sum()),
                **means,**contrast(means),worst=int(df.active_trim.max()),
                worst_action=int(df.action.max()),max_rounds=int(df.rounds.max()),
                exact_point=int(df.point.sum()),extra_decisions=int(df.more_than_best.sum()))


def outcome(df):
    df=df.dropna(subset=['actual'])
    y=df.actual.to_numpy()
    a=df.raw.to_numpy()>=.2
    rows=[]
    for name in METHODS:
        p=df[name].to_numpy()
        on=p>=.2-1.e-10
        rows.append(dict(method=name,n=len(y),event=y.mean(),risk=p.mean(),
                         absolute_ensemble_error=np.abs(p-df.raw.to_numpy()).mean(),
                         brier=np.mean((p-y)**2),alerts=on.mean(),different_from_ensemble=(a!=on).mean(),
                         disagreement=(on!=y).mean(),loss=np.where(on,1-y,4*y).mean()))
    return rows


def block(df,dates,span,seed=411,reps=4000):
    """Circular moving blocks resample days, not station-event rows."""
    cols=QUALITY+COST+TOTALS
    daily=df.groupby('date')[cols].sum().reindex(pd.to_datetime(dates),fill_value=0)
    arr=daily.to_numpy(float)
    assert arr[:,cols.index('total')].sum()==len(df)
    rng=np.random.default_rng(seed)
    n=len(arr)
    starts=rng.integers(n,size=(reps,(n+span-1)//span))
    ids=((starts[:,:,None]+np.arange(span))%n).reshape(reps,-1)[:,:n]
    weights=np.zeros((reps,n))
    np.add.at(weights,(np.arange(reps)[:,None],ids),1.)
    sums=weights@arr
    den=sums[:,cols.index('total')]
    keep=den>0
    values=dict(zip(cols,(sums[keep]/den[keep,None]).T))
    values.update(contrast(values))
    point=describe(df)
    result=[]
    for col,v in values.items():
        valid=v[np.isfinite(v)]
        lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
        result.append(dict(span=span,metric=col,estimate=point[col],lower=lo,upper=hi,valid=len(valid)))
    return result


def pooled_views(d):
    selected={'all':d,'hard':d[d.hard],'mixed':d[d.mixed],'nontrivial':d[d.nontrivial],
              'hard_resolved':d[d.hard&d.invariant],'hard_unresolved':d[d.hard&~d.invariant],
              'invariant':d[d.invariant],'best_ambiguous':d[~d.best_invariant],
              'hard_mixed':d[d.hard&d.mixed]}
    return selected


def gates(table):
    full=table[(table.group=='pooled')&(table.subset=='hard')].iloc[0]
    by=table[(table.group=='country')&(table.subset=='hard')]
    hits=((by.adj_improvement>=.5)&(by.invariant>=.75)).sum()
    has=int((by.n>0).sum())
    retained=(by.retained>=.99)&(by.stage_abs<=.003)
    return dict(e4b_retention=float(full.retained),e4b_gap=float(full.stage_abs),
                e4b_countries=int(retained.sum()),
                e4b_pass=bool(full.retained>=.99 and full.stage_abs<=.003 and retained.sum()>=4
                             and 3*(2*(H-K)+1)<=np.triu(required(H,K),1).any(axis=0).sum()),
                n=int(full.n),countries=has,countries_pass=int(hits),
                eligibility=bool(full.n>=1000 and has>=3),
                vs_adjacent=bool(full.adj_improvement>=.5 and full.invariant>=.75 and hits>=3),
                vs_elementary=bool(full.elem_improvement>=.15 and full.elem_abs>=.01),
                vs_stronger=bool(full.best_improvement>=.15 and full.best_abs>=.01),
                cost_endpoints=bool(full.active_trim_vs_fixed>=.25),
                cost_decision=bool(full.action_vs_fixed>=.25),
                cost_endpoints_stronger=bool(full.active_trim_vs_fixed_trim>=.25),
                cost_decision_stronger=bool(full.action_vs_fixed_trim>=.25))


def run(split,root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    src=root/split
    cov=pd.concat([pd.read_csv(src/(c+'_coverage.csv')) for c in COUNTRIES],ignore_index=True)
    coverage=cov.groupby(['country','field']).agg(sites=('sid','nunique'),origins=('origins','sum'),
                   valid=('valid','sum'),f_missing=('f_missing','sum'),o_missing=('o_missing','sum'),
                   matches=('pairs','sum'),discrepancies=('unequal','sum'),
                   forecast_min=('f_min','min'),forecast_max=('f_max','max'),
                   observation_min=('o_min','min'),observation_max=('o_max','max'))
    coverage.to_csv(dest/'coverage.csv')
    d=stats(pd.concat([pd.read_parquet(src/(c+'.parquet')) for c in COUNTRIES],ignore_index=True))
    d['date']=pd.to_datetime(d.date)
    assert not d[['date','country','sid','event']].duplicated().any()
    assert len(d)==int((cov.valid*np.where(cov.field=='t2m',2,1)).sum())
    records=[]
    outcome_records=[]
    for name,subset in pooled_views(d).items():
        records.append(dict(group='pooled',label='all',subset=name,**describe(subset)))
        if subset.actual.notna().any():
            for row in outcome(subset):outcome_records.append(dict(subset=name,group='pooled',label='all',**row))
    for grouping in ['country','event']:
        for label,sample in d.groupby(grouping):
            for name in ['all','hard','mixed','invariant']:
                subset=sample if name=='all' else sample[sample[name]]
                records.append(dict(group=grouping,label=label,subset=name,**describe(subset)))
                if subset.actual.notna().any():
                    for row in outcome(subset):outcome_records.append(dict(subset=name,group=grouping,label=label,**row))
            other=d[d.hard&(d[grouping]!=label)]
            records.append(dict(group='omit_'+grouping,label=label,subset='hard',**describe(other)))
    table=pd.DataFrame(records)
    table.to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(outcome_records).to_csv(dest/'outcomes.csv',index=False)
    ratios=[]
    for key in ['country','event']:
        for sel in ['all','hard','mixed']:
            sub=table[(table.group==key)&(table.subset==sel)]
            mean=sub[QUALITY+COST+TOTALS].mean().to_dict()
            ratios.append(dict(group=key,subset=sel,**mean,**contrast(mean)))
    pd.DataFrame(ratios).to_csv(dest/'balanced.csv',index=False)
    obs=d.dropna(subset=['actual']).copy()
    obs['bin']=np.minimum(np.floor(10*obs.raw).astype(int),9)
    obs.groupby(['event','bin']).agg(n=('actual','size'),frequency=('actual','mean'),risk=('raw','mean'),
                lower=('lo','mean'),upper=('hi','mean')).to_csv(dest/'calibration.csv')
    blocks=[]
    for span in (7,14,28):
        for label,sample in [('hard',d[d.hard]),('all',d)]:
            if len(sample):
                for row in block(sample,DATES[SPLITS[split]],span):blocks.append(dict(subset=label,**row))
    pd.DataFrame(blocks).to_csv(dest/'blocks.csv',index=False)
    result=gates(table)
    result.update(split=split,validation_checks=int(d.checked.sum()),total=int(len(d)),
                  mask_count=int(np.triu(required(H,K),1).any(axis=0).sum()),
                  scalar_count=int(np.triu(required(H,K),1).sum()),full_count=H*(H-1)//2)
    (dest/'gates.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    print(table[(table.subset=='hard')&table.group.isin(['pooled','country','event'])][
        ['label','n','invariant','adj_width','width','elem_width','best_width','cap1_width','more_than_best','fixed_trim','active_trim','action']].round(5).to_string(index=False))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--split',choices=SPLITS,required=True)
    a.add_argument('--root',type=Path,default=Path('local/e4'))
    a.add_argument('--dest',type=Path,default=Path(__file__).parent/'results'/'weather')
    args=a.parse_args()
    run(args.split,args.root,args.dest/args.split)

