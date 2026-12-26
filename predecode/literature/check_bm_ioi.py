"""Verify which Hadamard effect BM names 'raw' in IOI, without any model outputs."""
import json,re,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
file=ROOT/'cache/native/ioi-test.json'
raw=file.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='030354654ea1b0b0147eb07f427be0f1ac71beed63a784a76d1581f52e722ebc'
records=json.loads(raw);assert len(records)==1000
keys=('', 's1_io_flip_counterfactual', 's2_io_flip_counterfactual','s1_ioi_flip_s2_ioi_flip_counterfactual')
terms=Counter()
patterns=Counter()
for i,row in enumerate(records):
    # factor_bench.grouping remaps 0,2,3,1 then swaps both column pairs on odd groups.
    perm=(0,2,3,1) if i%2==0 else (2,0,1,3)
    records4=[row[keys[k]] if keys[k] else row for k in perm]
    names=row['choices']
    mentions=[];role=[];order=[];truth=[];scores=[]
    for q in records4:
        names3=[m.group(0) for m in re.finditer(r'(?<!\w)(?:'+'|'.join(map(re.escape,names))+r')(?!\w)',q['prompt'])]
        assert len(names3)==3 and set(names3[:2])==set(names)
        v=[names.index(a) for a in names3]
        mentions.append(v)
        role.append(v[2]);order.append(v[0]);truth.append(q['answerKey'])
        # No query semantics, candidate positions or answer label in this score.
        scores.append([-int(v[-1]==j) for j in range(2)])
    assert truth[0]!=truth[1] and truth==[truth[0],truth[1],truth[1],truth[0]]
    assert order==[order[0],order[0],1-order[0],1-order[0]]
    assert all(r==1-t for r,t in zip(role,truth))
    sign=lambda x:tuple(1 if r==x[0] else -1 for r in x)
    o,f=map(sign,[order,role])
    assert o==(1,1,-1,-1) and f==(1,-1,-1,1)
    assert tuple(a*b for a,b in zip(o,f))==(1,-1,1,-1)
    patterns[tuple(map(tuple,mentions))]+=1
    for name,effect in [('order',o),('last',f),('interaction',(1,-1,1,-1))]:
        contrast=[sum(s*w[j] for s,w in zip(effect,scores)) for j in range(2)]
        if contrast[0]==contrast[1]:
            terms[name,'tie']+=1
        else:
            assert contrast[truth[0]]>contrast[truth[1]]
            terms[name,'correct']+=1
print('name order patterns',dict(patterns))
print('tally',dict(terms))
assert terms==Counter({('order','tie'):1000,('last','correct'):1000,('interaction','tie'):1000})
