"""Secondary test on fresh nouns after the transition at 10/11 was observed."""
from experiment import ROOT,load,HEADS,pairs
import pandas as pd
import numpy as np
NEW=pairs("""brother brothers sister sisters traveler travelers scientist scientists pilot pilots coach coaches judge judges painter painters
runner runners sailor sailors dancer dancers manager managers poet poets engineer engineers father fathers mother mothers
prince princes baby babies teenager teenagers customer customers businessman businessmen professor professors reader readers director directors
lion lions tiger tigers bear bears monkey monkeys duck ducks elephant elephants wolf wolves goat goats""")
assert len(NEW)==len(set(NEW))==32 and not set(NEW)&set(HEADS)
def run():
    import torch
    tok,m=load()
    layer=m.albert.encoder.albert_layer_groups[0].albert_layers[0]
    choices=tok.encode('is are',add_special_tokens=False).ids
    rows=[]
    with torch.inference_mode():
        for case,tail in [('plain',''),('sg',' behind the gate'),('pl',' behind the gates')]:
            texts=[f'The {w}{tail} [MASK] ready.' for head in NEW for w in head]
            x=torch.tensor([tok.encode(w).ids for w in texts])
            mask=3 if not tail else 6
            assert (x[:,mask]==4).all()
            opposite=np.arange(64)^1
            same=(np.arange(64)+16)%64
            for other in (opposite,same):assert (x!=x[other]).sum()==64 and (x[:,2]!=x[other,2]).all()
            states=m.albert(x,output_hidden_states=True).hidden_states
            for k in (10,11):
                z=states[k].repeat(3,1,1)
                z[64:128,mask]=states[k][opposite,mask]
                z[128:,mask]=states[k][same,mask]
                for _ in range(k,12):z=layer(z)[0]
                scores=m.predictions(z[:,mask])[:,choices]
                base,swap,control=(scores[:,1]-scores[:,0]).numpy().reshape(3,64)
                rows.append(pd.DataFrame(dict(text=texts,case=case,step=k,noun=np.repeat([h[0] for h in NEW],2),
                        label=np.arange(64)%2,clean=base,mask=swap,same_mask=control)))
    ans=pd.concat(rows,ignore_index=True)
    ans.to_csv(ROOT/'holdout.csv',index=False)
    return ans

def check(ans):
    assert set(ans.noun)=={h[0] for h in NEW} and len(ans)==384
    assert ans.groupby(['step','text']).size().eq(1).all()
    assert ans.groupby('step').size().eq(192).all()
    hits=ans[['clean','mask','same_mask']].gt(0).eq(ans.label,axis=0)
    return hits.groupby(ans.step).sum()
if __name__=='__main__':print(check(run()))

def contrast(d,extra):
    """Exploratory 10-vs-11 estimate and fresh-vocabulary check."""
    rows=[]
    for name,q in [('original',d),('fresh',extra)]:
        hit=q['mask'].gt(0).eq(q.label)
        tab=hit.groupby([q.noun,q.step]).mean().unstack()
        diff=(tab[10]-tab[11])*100
        assert len(diff)==32
        vals=np.random.default_rng(2160).choice(diff.values,(10000,32)).mean(1)
        low,high=np.quantile(vals,[.025,.975])
        rows.append(dict(group=name,delta=diff.mean(),low=low,high=high,
                         decreased=int((diff>0).sum()),increased=int((diff<0).sum())))
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'late.csv',index=False)
    return out
