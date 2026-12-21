"""Fresh starts for the exploratory zero-prefix experiment."""
from experiment import ROOT,train
from check import certify,SUM
import numpy as np
import pandas as pd

def run():
    rows=[]
    tables={}
    for seed in range(200,210):
        for mode in ('three','pair','placebo','mean'):
            t,_,extra=train(seed,mode,diagnostic=True)
            tables[f'{mode}_{seed}']=t
            s=t[:,-1,1]
            valid=np.array([certify(t,j)['certified'] for j in range(3)])
            row=dict(mode=mode,seed=seed,plain=certify(t)['certified'],zero=valid[s[0]],
                     no_carry=valid[s[(SUM<10)&(SUM>0)]].mean(),carry=valid[s[SUM>=10]].mean(),
                     random_symbol=valid.mean(),**extra)
            rows.append(row)
        print('Дополнительная серия:',seed,flush=True)
    np.savez_compressed(ROOT/'repeat_machines.npz',**tables)
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'repeat.csv',index=False)
    print(d.groupby('mode').mean(numeric_only=True).T.round(4))
    return d

if __name__=='__main__':
    run()
