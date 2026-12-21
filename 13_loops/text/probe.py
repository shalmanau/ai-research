"""Diagnostic external reader, trained solely on intact sentences."""
from experiment import ROOT,load,corpus,HEADS
import pandas as pd
import numpy as np

def out_of_fold(x,labels,folds):
    # One ridge estimate for each held-out lexical group. Balanced intercept.
    x=x.astype(np.float64)
    preds=np.empty(len(x))
    for f in range(8):
        mask=folds==f
        tr=x[~mask]
        center=tr.mean(0)
        tr=tr-center
        g=tr@tr.T
        reg=max(.1*np.trace(g)/len(g),1e-8)
        beta=tr.T@np.linalg.solve(g+reg*np.eye(len(g)),2*labels[~mask]-1)
        preds[mask]=(x[mask]-center)@beta
    return preds

def run():
    import torch
    tok,m=load()
    df=corpus()
    groups=df.noun.map({n:i%8 for i,(n,_) in enumerate(HEADS)}).to_numpy()
    assert np.array_equal(groups,groups[df.same])
    assert np.array_equal(groups,groups[df.opposite])
    assert np.bincount(groups).tolist()==[48]*8
    features=np.empty((13,len(df),2,768),np.float32)
    with torch.inference_mode():
        for case,q in df.groupby('case',sort=False):
            x=torch.tensor([tok.encode(w).ids for w in q.text])
            mask=3 if case=='plain' else 6
            assert (x[:,mask]==tok.token_to_id('[MASK]')).all()
            states=m.albert(x,output_hidden_states=True).hidden_states
            for k,h in enumerate(states):
                features[k,q.id.to_numpy()]=h[:,[2,mask]].numpy()
            del states
    tabs=[]
    for k,h in enumerate(features):
        q=pd.DataFrame(dict(id=df.id,step=k,fold=groups))
        for i,col in enumerate(('subject_read','mask_read')):
            q[col]=out_of_fold(h[:,i],df.label.values,groups)
        tabs.append(q)
    result=pd.concat(tabs,ignore_index=True)
    result.to_csv(ROOT/'probes.csv',index=False)
    return result

def summarize(pred):
    df=corpus()
    rows=[]
    for step,g in pred.groupby('step'):
        p=g.sort_values('id')
        assert np.array_equal(p.id,df.id)
        s=p.subject_read.values>0
        h=p.mask_read.values>0
        fp=(s!=h).mean()
        matched=(s!=h[df.same]).mean()
        tpr=(s!=h[df.opposite]).mean()
        rows.append(dict(step=step,subject_acc=(s==df.label).mean(),mask_acc=(h==df.label).mean(),
            clean_flag=fp,same_flag=matched,swap_flag=tpr,balanced=(tpr+1-fp)/2))
    ans=pd.DataFrame(rows)
    ans.to_csv(ROOT/'detection.csv',index=False)
    return ans
if __name__=='__main__':print((summarize(run()).set_index('step')*100).round(2))
