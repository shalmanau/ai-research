"""Static re-aggregation of DC, optional CPython assertions are required.
No ORT runtime or network. Execute from indexbridge.
"""
from pathlib import Path
from collections import Counter
import gzip,json,random,statistics
from review_ghost import select,docs,CATALOG,CACHE,compare_eight,summarize8,pair,wilson,quantiles
import sys
if '--full' not in sys.argv:sys.argv.append('--full')


def checked(log,shapes,subject):
    t=log['arms'][subject]
    U,V=t['oracle'],log['serial']
    assert len(V)==len(U)==8 and len(log['reference'])==8
    vocab,kv=shapes
    assert t['logit_count']==8*vocab
    assert t['kv_count']==40*kv and t['cross_kv_count']==33*kv
    assert (t['kv_changed']==0)==(t['kv']==log['kv'])
    assert (t['cross_logit_changed']==0)==(t['alternative']['hash']==U[0]['hash'])
    diffs=sum(x['hash']!=y['hash'] for x,y in zip(U,V))
    assert diffs<=t['logit_changed']<=diffs*vocab
    assert 0<=t['cross_kv_changed']<=kv and 0<=t['kv_changed']<=8*kv
    assert 0<=t['cross_logit_changed']<=vocab
    out=dict(kv_bad=t['kv_changed']>0,cross_kv_bad=t['cross_kv_changed']>0,
             cross_first=t['cross_logit_changed']>0,any_bad=bool(t['kv_changed'] or t['logit_changed']),
             any_bad_with_alt=any(t[k] for k in ('kv_changed','logit_changed','cross_kv_changed','cross_logit_changed')),
             seconds=t['seconds'],seconds_alt=t['alternate_seconds'],serial_seconds=sum(log['reference']))
    for k in ('kv_changed','cross_kv_changed','logit_changed','cross_logit_changed'):out[k]=t[k]
    return out


def summarize(arm,shapes):
    rows=list(arm.values())
    n=len(rows)
    vocab,kv=shapes
    d=summarize8(arm)
    for k in ('kv_bad','cross_kv_bad','cross_first','any_bad','any_bad_with_alt'):
        d[k]=wilson(sum(int(r[k]) for r in rows),n)
    for k,m in (('kv_changed',8*kv),('cross_kv_changed',kv),('logit_changed',8*vocab),('cross_logit_changed',vocab)):
        d[k]=[sum(x[k] for x in rows),m*n]
    d['median_ratio']=statistics.median(r['seconds']/r['serial_seconds'] for r in rows)
    d['ratio']=d['sum_s']/d['sum_serial_s']
    d['faster_than_serial']=sum(r['seconds']<r['serial_seconds'] for r in rows)
    d['median_alt_seconds']=statistics.median(r['seconds_alt'] for r in rows)
    d['order']={str(i):{'count':sum(x['order']==i for x in rows),'median_seconds':statistics.median(x['seconds'] for x in rows if x['order']==i)}
                for i in sorted({x['order'] for x in rows})}
    d['quantiles_logit_changes']=quantiles(r['logit_changed'] for r in rows)
    d['quantiles_kv_changes']=quantiles(r['kv_changed'] for r in rows)
    d['quantiles_linf']=quantiles(r['maximum'] for r in rows)
    return d


def run(tag='smol'):
    path=Path('../data/dclocal/dc-'+tag+'.json.gz')
    data=json.loads(gzip.decompress(path.read_bytes()))
    assert data['complete'] and data['count']==len(data['runs'])==96
    assert data['start']==224 and data['flag'] and data['threads']==1
    assert data['model']==CATALOG[tag]
    cfg=json.loads((CACHE/(tag+'-config.json')).read_text())
    spec,ban,shape=select(tag,docs(),limit=320)
    assert len(spec)==320
    if tag=='smol':
        dependency=json.loads(Path('review_dependency.json').read_text())
        record=dependency['aligned']
        assert record['graph_hash']==data['setup']['g_hash'] and record['possible_logit_edges']==record['possible_kv_edges']==0
    early=spec[:224];hold=spec[224:]
    overlap={x[2] for x in early}&{x[2] for x in hold}
    assert not {x[0] for x in early}&{x[0] for x in hold}
    assert not overlap and len({x[2] for x in hold})==96
    cfg_fields=('version','threads','flag','start','count','setup')
    shapes=cfg['vocab_size'],shape['kv_width']*shape['kv_blocks']
    measured={k:data[k] for k in cfg_fields}
    measured.update(cpu=data['cpu']['model'],vocabulary=shapes[0],kv_per_row=shapes[1],
                    repeated_prefixes=96-len({x[2] for x in hold}),prefix_overlaps=len(overlap),
                    possible_candidates_per_state=shapes[0]**7)
    names=('base','aligned','local')
    arms={s:{} for s in names}
    trials=Counter()
    for r,(i,h,p,special,gold) in zip(data['runs'],hold):
        assert r['document']==i and r['ids_digest']==h
        assert set(r['arms'])==set(names)
        expected=list(names);random.Random(117211+i).shuffle(expected)
        assert r['order']==expected
        trials[' '.join(expected)]+=1
        for key in arms:
            detail=checked(r,shapes,key)
            detail.update(compare_eight(r,r['arms'][key],ban,special,gold))
            detail['order']=expected.index(key)
            arms[key][i]=detail
            assert detail['drift']==detail['cross_first']
    measured['order']=dict(trials)
    measured['arms']={k:summarize(z,shapes) for k,z in arms.items()}
    paired={}
    for x,y in (('base','local'),('base','aligned'),('local','aligned')):
        result={k:pair(arms[x],arms[y],k) for k in ('flip','drift','reject','bonus_only','kv_bad','any_bad_with_alt')}
        result.update(median_time_ratio=statistics.median(arms[y][i]['seconds']/arms[x][i]['seconds'] for i in arms[x]),
                      time_ratio=measured['arms'][y]['sum_s']/measured['arms'][x]['sum_s'],
                      faster=sum(arms[y][i]['seconds']<arms[x][i]['seconds'] for i in arms[x]))
        paired[x+'_'+y]=result
    measured['paired']=paired
    return measured


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    out=run(*[s for s in sys.argv[1:] if not s.startswith('-')])
    for key,v in out['arms'].items():print(key,*[(k,v[k]) for k in ('reject','flip','bonus_only','kv_changed','cross_kv_changed','logit_changed','cross_logit_changed','any_bad_with_alt','sum_s','ratio')])
    Path('review_dc.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
