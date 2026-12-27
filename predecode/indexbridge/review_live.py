"""Cross-check official live CQ CPU logs and task/source split. No prompt text emitted."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, csv, random
import numpy as np
import pyarrow.parquet as pq

def sha(s):
    if isinstance(s,str):s=s.encode()
    return hashlib.sha256(s).hexdigest()


def group_sets():
    src=Path('../cache/cq')
    p=src/'data/test-00000-of-00001.parquet'
    assert sha(p.read_bytes())=='9f78b1a2378b96b24d158a6fe83d69aa18e43a360ae3b7d0891c02f660cc6222'
    table=pq.read_table(p,columns=['id','before'],use_threads=False).to_pylist()
    x={r['id']:(sha(r['before']),sha(''.join(r['before'].split()))) for r in table}
    assert len(x)==105
    train=set(sorted(x,key=lambda s:sha(str(s)))[:21])
    ordered=sorted(set(x)-train,key=lambda g:sha('CR-live/'+str(g)))
    tx=set();ty=set();pregroups=defaultdict(set)
    for name,file in (('cie','canitedit.jsonl'),('hef','human_eval_fix.jsonl')):
        with (src/(name+'-rows.csv')).open() as meta:
            dev={int(row['id']) for row in csv.DictReader(meta) if row['split']=='dev'}
        with (src/file).open() as raw:
            for i,line in enumerate(raw):
                row=json.loads(line)
                if name=='cie':
                    grp=int(row['metadata']['dataset_sample'].split('/')[-1])
                    pregroups[grp].add(sha(row['source']))
                if i not in dev:continue
                for text,record in ((row['source'],tx),(row['prediction'] or '',ty)):
                    if text:
                        record.add(sha(text))
                        record.add(sha(''.join(text.split())))
    return x,train,ordered,tx,ty,pregroups


def run():
    x,train,ordered,tx,ty,pregroups=group_sets()
    root=Path('../data/cqcpu')
    data=json.loads((root/'cq-hardware-cpu.json').read_text())
    meta=data['metadata'];g=data['groups']
    ids=[r['task'] for r in g]
    valid=[i for i in ordered if i not in set(meta['oversize'])]
    assert ids==meta['selected'][:len(g)]==valid[:len(g)]
    assert len(ids)==len(set(ids)) and set(ids).isdisjoint(train)
    assert all(r['p']<=1200 for r in g)
    results=dict(n=len(g),max_tokens=meta['limit'],draft_width=meta['width'],
        source_distinct=len({x[i][0] for i in ids}),
        same_source_for_pair_of_prediction_and_live_ids=sum(x[i][0] in pregroups[i] for i in ids),
        source_match_train=sum(x[i][0] in tx for i in ids),
        source_match_train_after_strip=sum(x[i][1] in tx for i in ids),
        source_match_train_output_after_strip=sum(x[i][1] in ty for i in ids),
        arm_setup=meta['setup'],prefill=sum(r['prefill'] for r in g),
        oversize=len(meta['oversize']))
    rng=random.Random(meta['key'])
    for item in g:
        order=meta['arms'].copy();rng.shuffle(order)
        assert [r['mode'] for r in item['rows']]==order
        assert item['distinct']==len({r['sha'] for r in item['rows']})
        for r in item['rows']:
            assert len(r['ends'])==r['calls'] and r['ends'][-1]==r['tokens']
            assert all(1<=a-b<=17 for a,b in zip(r['ends'],[0]+r['ends'][:-1]))
            assert r['cap']==(100*r['tokens']+529*16*r['edits']+1699)//1700
            assert r['positions']==r['calls']+r['nodes']
            assert r['ended'] or r['tokens']==meta['limit']
            if r['mode'] in ('strict','paid_learn2'):
                assert r['max_gap']<=0 and r['calls']<=r['cap']
    results['hash_disagreements']=sum(i['distinct']!=1 for i in g)
    rows=[{a['mode']:a for a in rec['rows']} for rec in g]
    assert all(set(r)==set(meta['arms']) for r in rows)
    first=[r['single'] for r in rows]
    results.update(finished=sum(r['ended'] for r in first),clipped=sum(not r['ended'] for r in first),
        d_zero=sum(not r['edits'] for r in first),clipped_d_zero=sum(not r['edits'] and not r['ended'] for r in first),
        finished_d_zero=sum(not r['edits'] and r['ended'] for r in first))
    qq={}
    with Path('../results/cq-cpu.csv').open() as f:
        for record in csv.DictReader(f):
            mode=record['mode']
            for key in ('calls','tokens','nodes','positions','seconds','forced','edits','ended'):
                assert abs(float(record[key])-sum(r[mode][key] for r in rows))<1e-8
    for case,idx in {
        'all':range(len(g)),
        'finished':[j for j,r in enumerate(first) if r['ended']],
        'clipped':[j for j,r in enumerate(first) if not r['ended']],
        'nonzero_d':[j for j,r in enumerate(first) if r['edits']],
        'zero_d':[j for j,r in enumerate(first) if not r['edits']],
    }.items():
        if not len(idx):continue
        samples=np.random.default_rng(4118).integers(0,len(idx),(20000,len(idx)))
        qq[case]={}
        for ref in ('first','free_backoff','free_learn2','strict','single'):
            qq[case][ref]={}
            for key in ('calls','positions','seconds'):
                a,b=(np.asarray([rows[j][m][key] for j in idx]) for m in ('paid_learn2',ref))
                boot=100*(1-a[samples].sum(1)/b[samples].sum(1))
                lo,hi=np.percentile(boot,[2.5,97.5])
                qq[case][ref][key]=dict(n=len(idx),paid=float(a.sum()),ref=float(b.sum()),
                    saving=100*(1-float(a.sum()/b.sum())),lo=float(lo),hi=float(hi))
    print(results,flush=True)
    results['comparison']=qq
    return results

if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    Path('review_live.json').write_text(json.dumps(run(),indent=2)+'\n')
