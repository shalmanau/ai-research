"""Exploratory observation coding and threshold sensitivity, after E4 test results."""
from pathlib import Path
import numpy as np
import pandas as pd
from .weather_data import COUNTRIES,arrays,DATES,SPLITS
from .weather_eval import occurred,K

def run(root,split):
    records=[]
    for country in COUNTRIES:
        frame=pd.read_parquet(root/split/(country+'.parquet'))
        base=frame[frame.event=='cloud'].set_index(['sid','date']).sort_index()
        for sid,field,f,o in arrays(country,split):
            if field!='tcc':continue
            local=base.loc[sid].sort_index()
            assert np.array_equal(local.index.values,DATES[SPLITS[split]])
            obs=o[np.isfinite(o)]
            keep=np.isfinite(o).all(1)&np.isfinite(f).all(axis=(1,2))
            r={'country':country,'sid':sid,'readings':len(obs),'oktas':np.isclose(obs*8,np.rint(obs*8),atol=1.e-6).sum(),
               'sevens':(obs==.875).sum(),'overcast':(obs==1).sum()}
            for label,valid in [('complete',keep),('hard',keep&local.hard.to_numpy())]:
                row={**r,'panel':label,'rows':int(valid.sum())}
                y=occurred(o[valid]>=.875,K)
                np.testing.assert_array_equal(y,local.actual.to_numpy()[valid])
                row['actual']=int(y.sum())
                row['actual_strict']=int(occurred(o[valid]>.875,K).sum())
                fv=f[valid]
                for tag,thr in [('issued',.875),('nearest',6.5/8),('generous',.75)]:
                    a=occurred(fv>=thr,K).mean(1)
                    if tag=='issued':np.testing.assert_allclose(a,local.raw.to_numpy()[valid])
                    row[tag]=a.sum()
                    row[tag+'_brier']=((a-y)**2).sum()
                row['individual_obs']=(o[valid]>=.875).sum()/20.
                row['individual_f']=(fv>=.875).sum()/(20.*51)
                records.append(row)
    data=pd.DataFrame(records)
    out=data.drop(columns='sid').groupby(['panel','country']).sum()
    print(out[['readings','oktas','sevens','rows','actual','actual_strict']].to_string())
    overall=data.drop(columns=['sid','country']).groupby('panel').sum()
    print(overall.iloc[:,5:].div(overall.rows,axis=0).round(5).to_string())
    dest=Path(__file__).parent/'results'/'weather'/split/'coding_diagnostic.csv'
    out.to_csv(dest)

if __name__=='__main__':
    for s in ['dev','test']:run(Path('local/e4'),s)
