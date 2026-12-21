"""Exploratory blind tests of the artificial order. Higher values indicate a mark."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def run():
    data=np.load('measurements.npz')
    emb=data['en1'].reshape(88,10,-1)
    length=data['lenen1'].reshape(88,10)
    r=np.random.default_rng(108)
    trend=np.linspace(-1,1,10)
    rows=[]
    for seed in range(32):
        key=np.random.default_rng(7300+seed).normal(size=384)
        bit=r.permutation(np.repeat([-1,1],44))
        rand=r.random((88,10)).argsort(1)
        def features(order):
            v=emb[np.arange(88)[:,None],order]
            z=np.take_along_axis(length,order,axis=1)
            return dict(length_slope=abs(z@trend)/z.std(1),
                        vector_slope=np.linalg.norm(np.einsum('btc,t->bc',v,trend),axis=1),
                        neighbour=(v[:,1:]*v[:,:-1]).sum(2).mean(1))
        control=features(rand)
        for method,score in [('semantic',emb@key),('length',length)]:
            marked=features((bit[:,None]*score+r.random(score.shape)*1e-8).argsort(1))
            for k in control:
                auc=roc_auc_score(np.repeat([0,1],88),np.r_[control[k],marked[k]])
                rows.append(dict(seed=seed,method=method,feature=k,auc=auc))
    d=pd.DataFrame(rows)
    d.to_csv('visibility.csv',index=False)
    print(d.groupby(['method','feature']).auc.agg(['mean','std']).round(4))
    return d
if __name__=='__main__':
    run()
