"""Recompute the checks directly from saved scores. No model or internet needed."""
import numpy as np
import pandas as pd
from pathlib import Path
from experiment import corpus
ROOT=Path(__file__).resolve().parent

def validate():
    t=pd.read_csv(ROOT/'sentences.csv')
    pd.testing.assert_frame_equal(corpus(),t)
    a=pd.read_csv(ROOT/'margins.csv').sort_values(['step','id'])
    assert len(a)==384*13 and len(t)==384
    assert np.isfinite(a.values).all() and len(t.text.unique())==384
    assert (t.label.values==t.label.values[t.same]).all()
    assert (t.label.values!=t.label.values[t.opposite]).all()
    assert (t.label.values[::2]==0).all()
    def grid(k):
        return a[k].values.reshape(13,384)
    check=np.testing.assert_allclose
    s0=grid('clean')
    check(s0,np.tile(s0[0],(13,1)))
    check(grid('whole'),s0[:,t.opposite])
    for arm in ['subject','mask','other']:
        check(grid('no_'+arm),grid(arm)[:,t.opposite])
    check(grid('mask')[0],s0[0],atol=2e-4)
    check(grid('subject')[0],grid('whole')[0],atol=2e-4)
    check(grid('other')[0],s0[0],atol=2e-4)
    check(grid('mask')[-1],grid('whole')[-1],atol=2e-4)
    check(grid('same_mask')[-1],s0[-1][t.same],atol=2e-4)
    check(grid('subject')[-1],s0[-1],atol=2e-4)
    check(grid('instant')[-1],s0[-1],atol=2e-4)
    s=pd.read_csv(ROOT/'summary.csv').query("group=='all'")
    assert s.n.eq(384).all()
    for arm in ['subject','mask','other','clean','whole','same_mask','no_mask']:
        check(s[arm].values,100*((grid(arm)>0)==t.label.values).mean(1))
    f=pd.read_csv(ROOT/'effects.csv').sort_values(['step','id'])
    # Independent formula for each Shapley effect using coalition sizes.
    for i,j,k in [('mask','subject','other'),('subject','other','mask'),('other','mask','subject')]:
        effect=(grid(i)-s0)/3+(grid('no_'+k)-grid(j)+grid('no_'+j)-grid(k))/6+(grid('whole')-grid('no_'+i))/3
        check(effect[:,::2].flatten(),f[i+'_phi'],atol=2e-6)
    print('Проверены 384 предложения, 13 границ, все 8 комбинаций состояний и контроль того же числа.')

if __name__=='__main__':validate()

def check_probes():
    t=pd.read_csv(ROOT/'sentences.csv')
    g=pd.read_csv(ROOT/'probes.csv').sort_values(['step','id'])
    u=pd.read_csv(ROOT/'detection.csv').sort_values('step')
    assert len(g)==13*384 and len(u)==13
    assert g.merge(t,on='id').groupby('noun').fold.nunique().eq(1).all()
    assert g.merge(t,on='id').groupby('fold').noun.nunique().eq(4).all()
    for k,r in u.iterrows():
        p=g[g.step==k]
        assert np.array_equal(p.id,t.id)
        s=p.subject_read.values>0
        h=p.mask_read.values>0
        # The single-position positives have identical populations in both conditions.
        assert np.array_equal(np.sort(p.mask_read.values),np.sort(p.mask_read.values[t.opposite]))
        a=(s==h).mean()
        b=(s!=h[t.opposite]).mean()
        np.testing.assert_allclose([r.subject_acc,r.mask_acc,r.clean_flag,r.swap_flag,r.same_flag,r.balanced],
            [(s==t.label).mean(),(h==t.label).mean(),1-a,b,(s!=h[t.same]).mean(),(a+b)/2])
    print('Проверено разбиение 32 подлежащих, все 4 992 пары оценок и метрики обнаружения.')
if __name__=='__main__':check_probes()
if __name__=='__main__':
    import holdout
    holdout.check(pd.read_csv(ROOT/'holdout.csv'))
    print('Проверено 192 примера на каждом из двух поздних шагов в дополнительной серии.')
