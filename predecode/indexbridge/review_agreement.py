"""Audit agreement with the primary CW digest logs. No network or model required."""
from pathlib import Path
import math, json, gzip

def check(name):
    for source in ('cwscan','cwlocal'):
        path=Path('../data')/source/('cw-'+name+'.json.gz')
        if not path.exists(): continue
        with gzip.open(path,'rt') as f:
            d=json.load(f)
        if d.get('complete'): break
    else:
        print(name,'incomplete primary log')
        return dict(model=name,primary_incomplete=True)
    s=json.loads(Path('review_static_'+name+'.json').read_text())
    assert d['input_sha']==s['sha'] and d['version']==s['version']
    assert d['complete'] and d['batches']==s['batches'][0]
    assert set(s['batches'][0]).isdisjoint(s['batches'][1])
    assert len(d['layers'])==s['layers']
    split=s['tests'][0]
    truth={b['node']:b for b in split['nodes']}
    assert len(truth)==len(d['layers'])
    rows=[]
    for a in d['layers']:
        b=truth[a['node']]
        assert a['rows']==split['valid_rows']
        metrics=a['laws']['rise']
        assert set(metrics)-{'current_zero'}<=set(b['stats'])
        entry=dict(node=a['node'],zero_points=a['zero_points']==b['zero'],
                   target_sha256=a['evidence']['rise']==b['truth_sha'],
                   static_sha256=a['evidence']['envelope']==b['envelope_sha'],
                   target_abs_delta=abs(metrics['envelope']['value']-b['peak']),
                   same_winner=metrics['envelope']['truth']==b['truth'])
        diffs={}
        for rule,metric in metrics.items():
            if rule=='current_zero':
                continue
            own=b['stats'][rule]
            if not metric['value'] and not b['peak']:
                continue
            for field,val in zip(('order','captured','fair','chance','first'),own):
                theirs=metric[field]
                if (theirs is None or val is None) and theirs==val:
                    continue
                if theirs is None or val is None or not math.isclose(theirs,val,abs_tol=1e-10):
                    diffs[rule+'.'+field]=[theirs,val]
        rows.append(dict(**entry,metric_deltas=diffs))
    print(name,len(rows),'z, rise, static, top, max, raw deltas',*[sum(r[c] for r in rows) for c in ('zero_points','target_sha256','static_sha256','same_winner')],max(r['target_abs_delta'] for r in rows),sum(len(r['metric_deltas']) for r in rows))
    return dict(model=name,source=source,matching_model_sha256=True,matching_batches=True,valid_rows=split['valid_rows'],
                version=d['version'],rows=rows)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    out=[check(name) for name in ('minilm','rte_deberta','qnli_electra','mrpc_roberta','sst_distilbert')]
    Path('review_agreement.json').write_text(json.dumps(out,indent=2)+'\n')
