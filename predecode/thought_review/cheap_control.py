"""Exploratory BT comparator. Same eight auxiliary features at native cost.
Uses archived training predictions only, with no inference and no file writes.
Usage: python -B thought_review/cheap_control.py <pilot-v3-training-output-dir>
"""
import os
for name in "MKL_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS".split():
    os.environ[name]="1"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
import numpy as np
from scipy.special import log_softmax
from thought import score

def extrapolated(item):
    branches=item['trace']['48']['branches']
    now=score.vector(branches['plain'])
    earlier=score.vector(branches['r3'])
    return log_softmax(2.*now-earlier)

def features(item, name):
    v=score.features(item)
    if name!='extra':return v[name]
    now=score.vector(item['trace']['48']['branches']['plain'])
    return v['native']+score.contrast(now,extrapolated(item))

def policy(rows,name):
    x=np.array([features(item,name) for item in rows])
    domain=np.array([item['domain'] for item in rows])
    active=np.array([not item['trace']['48']['ended'] for item in rows])
    fold=np.array([int(item['sha'][:8],16)%4 for item in rows])
    charge='native' if name=='extra' else name
    costs=lambda cap,model:np.array([score.bill(item,cap,model) for item in rows])
    target=costs(120,None)
    low=costs(48,charge)
    high=costs(192,charge)
    correct=lambda cap:np.array([item['trace'][cap]['hit'] for item in rows])
    early=correct('48');late=correct('192')
    delta=late-early
    pred=np.zeros(len(rows))
    go=np.zeros(len(rows),dtype=bool)
    for k in range(4):
        fit=active & (fold!=k)
        test=active & (fold==k)
        values=score.reg(x[fit],delta[fit],x)
        pred[test]=values[test]
        for d in np.unique(domain):
            train_d=fit & (domain==d)
            held_d=test & (domain==d)
            cut=max(0.,score.choose(values[train_d],low[train_d],high[train_d],target[train_d]))
            go[held_d]=values[held_d]>cut
    return dict(hit=np.where(go,late,early), go=go, score=pred, price=np.where(go,high,low))

def report(rows):
    assert set(r['split'] for r in rows)=={'train'}
    assert all(0<=r['rank']<512 for r in rows)
    domains=np.array([r['domain'] for r in rows])
    assert len(set(np.unique(domains,return_counts=True)[1]))==1
    target=np.array([score.bill(r,120) for r in rows])
    delta=np.array([r['trace']['192']['hit']-r['trace']['48']['hit'] for r in rows])
    folds=np.array([int(r['sha'][:8],16)%4 for r in rows])
    print('method domain n percent_correct cost_relative_to_120 pooled_auc_delta within_fold_auc_delta')
    for name in ('native','extra','shift','mirror'):
        model=policy(rows,name)
        for group in [*np.unique(domains),'all']:
            mask=domains==group if group!='all' else np.ones(len(rows),bool)
            switched=mask&(delta!=0)
            a=score.auc(delta[switched],model['score'][switched])
            numerator=0;denominator=0
            for d in np.unique(domains):
                for f in range(4):
                    m=switched&(domains==d)&(folds==f)
                    pairs=int((delta[m]==1).sum()*(delta[m]==-1).sum())
                    if pairs:
                        numerator+=pairs*score.auc(delta[m],model['score'][m])
                        denominator+=pairs
            print(name,group,mask.sum(),round(100*model['hit'][mask].mean(),3),
                  round(model['price'][mask].sum()/target[mask].sum(),5),
                  round(a,4),round(numerator/denominator,4) if denominator else 'NA')
    print('domain future_top1_changes runner_up_matches extrapolated_matches shift_matches mirror_matches')
    for d in np.unique(domains):
        counts=np.zeros(5,int)
        for row in rows:
            if row['domain']!=d or row['trace']['48']['ended']:continue
            now=row['trace']['48']['branches']
            later=row['trace']['192']['branches']
            plain=score.vector(now['plain'])
            future=score.vector(later['plain']).argmax()
            if future==plain.argmax():continue
            rival=plain.copy();rival[plain.argmax()]=-np.inf
            counts+=np.array([1,rival.argmax()==future,extrapolated(row).argmax()==future,
                               score.vector(now['shift']).argmax()==future,
                               score.vector(now['mirror']).argmax()==future],int)
        print(d,*counts)
if __name__=='__main__':
    dirs=[Path(p) for p in sys.argv[1:]]
    paths=[path for folder in dirs for path in folder.glob('bt-*.json.gz')]
    if not paths or any('-train-' not in path.name or '-test-' in path.name for path in paths):
        raise SystemExit('Supply only a v3 train folder. No files read.')
    report(score.read(dirs))
