"""Reconcile both original DL CSV files with traces and independent aggregates.

From indexbridge run after review_batch.py. Local raw files required.
"""
from pathlib import Path
import math,json,gzip,csv,hashlib


def read(name,keys):
    path=Path('../results/dl-'+name+'.csv')
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    out={tuple(row[k] for k in keys):row for row in rows}
    assert len(out)==len(rows)
    return out,dict(rows=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    report={}
    head=['tag','arm','ref']
    docs,report['documents']=read('documents',head+['document'])
    sums,report['summary']=read('summary',head)
    for tag in ('smol','qwen'):
        result=json.loads(Path('review_batch_result_'+tag+'.json').read_text())
        archive=Path('../data/dllocal/dl-'+tag+'.json.gz')
        data=json.load(gzip.open(archive))
        report['trace_'+tag]=hashlib.sha256(archive.read_bytes()).hexdigest()
        cfg=Path('../cache/cq/'+tag+'-config.json').read_bytes()
        assert hashlib.sha256(cfg).hexdigest()==data['model']['files']['config.json'][2]
        model=json.loads(cfg)
        d,residue=divmod(model['hidden_size'],model['num_attention_heads'])
        assert not residue and model.get('head_dim',d)==d
        rows=(32+data['limit']-1)*data['n']
        report['cells_per_assignment_'+tag]=dict(rows=rows,logits=rows*model['vocab_size'],
            kv=rows*2*model['num_hidden_layers']*model['num_key_value_heads']*d)
        lookup={}
        for row in data['runs']:
            for mode,z in row['arms'].items():
                for j,u in enumerate(z['docs']):
                    key=(mode,u['document'])
                    assert key not in lookup
                    lookup[key]=j,u
        L=data['limit']
        for k,r in [(k,'serial') for k in ['serial','base','base2','fixed','fixed2']]+[('base2','base'),('fixed2','fixed')]:
            key=(tag,k,r);total=sums.pop(key);n=0;early=0
            assert int(total['n'])==data['n'] and int(total['length'])==L
            for (mode,doc),(j,x) in lookup.items():
                if mode!=k:continue
                n+=1;early+=x['stop']<L
                jj,y=lookup[(r,doc)]
                obs=docs.pop(key+(str(doc),))
                assert j==jj==int(obs['slot'])
                differences=[a+1 for a,(u,v) in enumerate(zip(x['words'],y['words'])) if u!=v]
                assert int(obs['first_diff'])==(differences[0] if differences else 0)
                for t in ('natural','visible'):assert (x[t]!=y[t])==int(obs[t])
                for t in ('logits','kv'):assert sum(s!=u for s,u in zip(x[t],y[t]))==int(obs[t])
            assert n==data['n'] and early==int(total['early'])
            p=result['pairs'].get(k+'-'+r,{})
            for t in ('words','visible','natural','logits_first','kv_first','kv','logits'):
                assert p.get(t+('_steps' if t in ('kv','logits') else ''),0)==int(total[t])
            for agg,code in [('all','all'),('prefill','fill'),('decode','decode')]:
                q=result['speeds'][agg];sec=q['independent_sums']
                assert float(total[code])==sec[k] and float(total[code+'_ratio'])==sec[r]/sec[k]
                ci=[total[code+'_lo'],total[code+'_hi']]
                if k.endswith('2'):assert ci==['','']
                else:assert list(map(float,ci))==([1,1] if k=='serial' else q[k]['ci'])
    assert not docs and not sums
    Path('review_batch_compare.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    main()
