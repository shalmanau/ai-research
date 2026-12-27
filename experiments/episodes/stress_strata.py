"""E2 decision diagnostics, keeping the input-dependent cohorts explicit."""
from pathlib import Path
import numpy as np
import pandas as pd


def collect():
    root=Path('local')
    # Combine the little restartable files without thousands of pandas parsers.
    import io
    records=[p.read_text().splitlines() for p in (root/'e2').glob('*.csv')]
    assert len({r[0] for r in records})==1
    d=pd.read_csv(io.StringIO('\n'.join([records[0][0]]+[r[1] for r in records])))
    d=d.sort_values(['source','case'])
    base=pd.concat([pd.read_csv(p) for p in (root/'e1scores').glob('*-bounds.csv.gz')])
    d=d.merge(base[['source','case','actual','adj_fixed','threshold','lo','hi']],on=['source','case','actual'],validate='one_to_one')
    assert len(d)==len(base)
    assert np.abs(d.lo-d.local_lo).max()<1.e-8 and np.abs(d.hi-d.local_hi).max()<1.e-8
    for label in ('noisy','noisy2','free','free2','band','band2','local','global'):
        lo,hi=d[label+'_lo'],d[label+'_hi']
        d[label+'_fixed']=(lo>=.2)|(hi<.2)
        d[label+'_width']=hi-lo
        d[label+'_error']=np.where(d[label+'_fixed'],(lo>=.2)!=d.actual,np.nan)
        d[label+'_cost']=np.where(d[label+'_fixed'],np.where(lo>=.2,1-d.actual,4*d.actual),np.nan)
    d['flip']=d.local_decision!=d.global_decision
    return d


if __name__=='__main__':
    d=collect()
    groups={'all':d,'E1 adjacent ambiguous':d[~d.adj_fixed],
            'raw band adjacent ambiguous':d[~d.noisy2_fixed],
            'all moving adjacent ambiguous':d[~d.free2_fixed],
            'coherent band adjacent ambiguous':d[~d.band2_fixed]}
    measures=['actual','flip','local_loss','global_loss']+[v for v in d if v.endswith(('_fixed','_width','_error','_cost'))]
    out=pd.DataFrame([{'subset':k,'size':len(v),**v[measures].mean().to_dict()} for k,v in groups.items()])
    out.to_csv(Path(__file__).parent/'results'/'stress_strata.csv',index=False)
    print(out[['subset','size','flip','noisy_fixed','noisy_error','noisy_cost','local_fixed','local_loss']].round(5).to_string(index=False))
    for k in ('noisy','free','band'):
        print(k,1-d[k+'_width'].mean()/d[k+'2_width'].mean(),d.loc[~d[k+'2_fixed'],k+'_fixed'].mean())
