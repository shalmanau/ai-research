"""Analytic Gaussian test. Signal or null along a single direction."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from experiments.paths.offline import pair_weight, ucenter, estimate


def simulate(repetitions=512):
    rng = np.random.default_rng(1201)
    n = 128
    z = rng.normal(size=(repetitions, n, 32))
    y = ndtr(z[:,:,[0,1]]).transpose(0,2,1)
    rows=[]
    for rep,(x,g) in enumerate(zip(z,y)):
        d=abs(g[:,:,None]-g[:,None,:])
        c=ucenter(d)
        for m in [8,16,32]:
            for r in [1,4,32]:
                w=pair_weight(x,m,(np.eye(32),r))
                iid, raw, control=estimate(d,w,m,c)
                for j in [0,1]:
                    # For stratified U(0,1), risk=1/(6m^2), else 1/(6m).
                    truth=1/(6*m*(m if j<r else 1))
                    for meth, v in [('raw',raw),('control',control)]:
                        error=(v[j]-truth)*(6*m)
                        rows.append(dict(rep=rep,g=j,m=m,r=r,method=meth,truth=6*m*truth,
                                         error=error,se=error**2,negative=v[j]<0))
    df=pd.DataFrame(rows)
    out=df.groupby(['g','m','r','method']).agg(target=('truth','mean'),bias=('error','mean'),
                 sd=('error','std'),mse=('se','mean'),negative=('negative','mean'))
    out['bias_mcse']=out.sd/np.sqrt(repetitions)
    out['z']=out.bias/out.bias_mcse
    return out


if __name__=='__main__':
    results=simulate()
    results.to_csv(Path(__file__).parent/'results'/'S2_simulation.csv')
    print(results.loc[0].round(4))
    print('Largest absolute error in MCSE',results.z.abs().max())
