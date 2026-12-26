"""Optimistic nonadaptive upper envelope at the same sample budget.

Evaluate the convex hull of all mixtures of the three precomputed variants.
Rows of that hull are chosen in favor of the control using the aggregate test
scores, separately per network and per endpoint. Thresholds were calibrated
on CIFAR-10 beforehand. No test item is used to choose an adaptive layout.
"""
from axis_early import KS, BASE, SEEDS, collect, route, use, save
import csv
import numpy as np


def envelope(cost, values):
    """Values [draw,policy,metric], available budget [draw].

    Maximize expected values with mean cost <= budget. Extreme points have
    support at most two and any two-point vertex saturates the budget.
    """
    assert np.all(cost>=1-1.e-9) and np.all(cost<=16+1.e-9)
    cost=np.clip(cost,1.,16.)
    result=values[:,0]
    for j in range(1,len(KS)):
        for i in range(j):
            left=cost>=KS[i]
            w=((cost-KS[i])/(KS[j]-KS[i])).clip(max=1)[:,None]
            mix=(1-w)*values[:,i]+w*values[:,j]
            result=np.maximum(result,np.where(left[:,None],mix,-np.inf))
    return result


def main():
    with (BASE/'axis_early.csv').open() as f:
        ref={(int(r['cut']),r['method']):r for r in csv.DictReader(f) if r['task']=='cifar100'}
    rng=np.random.default_rng(14786)
    W=np.vstack([np.ones(588),rng.multinomial(588,np.full(588,1/588),size=10000)])/588
    rows=[]
    for cut in (4,8):
        data,scores=collect('cifar100',cut)
        data=data[:,:,:,:2]
        threshold=float(ref[cut,'calibrated']['threshold'])
        methods=dict(bound99=route(scores[...,1]>=.99),exact99=route(scores[...,2]>=.99),
                     calibrated=route(scores[...,0]>=threshold))
        for key,stop in methods.items():
            outcomes=use(data,stop)
            average=W@outcomes.mean(0)
            control=np.zeros_like(average)
            for s in range(len(SEEDS)):
                costs=W@KS[stop[s]]
                values=(W@data[s].reshape(588,-1)).reshape(len(W),3,2)
                control+=envelope(costs,values)/len(SEEDS)
            gaps=average-control
            q=np.percentile(gaps[1:],[2.5,97.5],axis=0)
            assert np.isclose(KS[stop].mean(),float(ref[cut,key]['mean_examples']))
            rec=dict(cut=cut,method=key,mean_examples=KS[stop].mean())
            for j,label in enumerate(('exact','agreement')):
                assert np.isclose(average[0,j],float(ref[cut,key][label]))
                assert control[0,j]+1.e-8>=float(ref[cut,key][label+'_random'])
                for suffix,v in zip(('', '_control', '_diff', '_lo', '_hi'),
                                    (average[0,j],control[0,j],gaps[0,j],*q[:,j])):
                    rec[label+suffix]=v
            rows.append(rec)
            print(cut,key,'agreement gain',round(gaps[0,1],3),q[:,1],flush=True)
    save(rows,'axis_envelope.csv')


if __name__=='__main__':main()
