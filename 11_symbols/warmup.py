"""Exploratory test: add one column of zero units and drop its output digit."""
import numpy as np
import pandas as pd
from check import ROOT,SEEDS,CONDITIONS,certify,execute,examples,read_codes,TRIPLES,SUM,N

def run(tables):
    rows=[]
    for mode in CONDITIONS:
        for i in SEEDS:
            t=tables[f'{mode}_{i}']
            row=dict(mode=mode,seed=i,plain_ok=certify(t)['certified'])
            # Extra step on 000 or an intentionally incorrect 999 prefix.
            k=t.shape[1]-1
            warm=int(t[0,k,1])
            wrong=int(t[-1,k,1])
            _,codes=read_codes(t)
            row.update(zero_state=warm,nines_state=wrong,coincide=int(warm==wrong),
                       warm_ok=certify(t,warm)['certified'],nines_ok=certify(t,wrong)['certified'])
            # A local error test specific to the three-token alphabet.
            if k==3 and len(set(codes))==3:
                for s,c,tag in [(k,0,'start')]+[(a,j,f'carry{j}') for j,a in enumerate(codes)]:
                    row[tag+'_errors']=int(np.sum((t[:,s,0]!=(SUM+c)%10)|(t[:,s,1]!=codes[(SUM+c)//10])))
            for n in (4,20,100):
                x,y,_=examples(n)
                for key,state in [('plain',k),('warm',warm),('nines',wrong)]:
                    yp,_=execute(t,x,state=np.full(N,state))
                    row[f'{key}{n}']=(yp==y).all(0).mean()
            rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'warmup.csv',index=False)
    print(d.groupby('mode').mean(numeric_only=True).T.round(4))
    return d

if __name__=='__main__':
    run(dict(np.load(ROOT/'machines.npz')))
