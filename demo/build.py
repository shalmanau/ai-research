"""Rebuild self-contained demonstrations from saved parameters. Run after the three studies."""
import base64
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
def read(p):
    return json.loads((root/p).read_text())
def export(p,skip=()):
    out={}
    for k,v in np.load(root/p).items():
        if k not in skip:
            out[k]={'data':base64.b64encode(v.astype('<f4').tobytes()).decode(),'shape':v.shape}
    return out
data=dict(retina=read('10_genome/demo.json'),dna=export('10_genome/dna.npz'),symbols=read('11_symbols/demo.json'))
with np.load(root/'11_symbols/machines.npz') as machines:
    for dest,model in [('other','pair_103'),('startup','placebo_100')]:
        data[dest]={k:t.tolist() for k,t in zip(sorted(data['symbols']['table']),machines[model])}
assert [t[0] for t in data['other']['000'][:3]]==[2,0,1]
assert [t[0] for t in data['symbols']['table']['000'][:3]]==[1,0,2]
assert data['startup']['122'][3]==[5,0]

def transplant(name):
    prefix='12_transplant/'+name
    m=np.load(root/(prefix+'_example.npz'))
    d=np.load(root/(prefix+'_14.npz'))
    assert np.array_equal(d['test_label'],m['test_y'])
    # 3 first examples per class and the first error per class. Retain true IDs.
    rows=[]
    for k in range(10):
        ids=np.flatnonzero(m['test_y']==k)
        wrong=ids[m['test_pred'][ids]!=k]
        for ix in np.unique(np.r_[ids[:3],wrong[:1]]):
            rows.append([int(ix),k,int(m['original_pred'][ix]),int(m['test_pred'][ix]),d['test_sum'][ix].tolist()])
    return dict(model=export(prefix+'_example.npz',['test_pred','original_pred','test_y']),rows=rows)
data['transfers']={k:transplant(k) for k in ['mnist','fashion']}
template=Path(__file__).with_name('template.html').read_text(encoding='utf-8')
(root/'lab.html').write_text(template.replace('/*MODELS*/null',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
