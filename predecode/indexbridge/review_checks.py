"""Reconcile the headline numbers within the compact audit package.

Standard library only. These tests are secondary checks of the stored summaries.
Recomputing numerical results needs the primary files and analysis scripts.
"""
from pathlib import Path
import json


def read(stem):
    return json.loads(Path(__file__).with_name('review_'+stem+'.json').read_text())


def main():
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    a=read('ghost_summary')['measurements']
    v=read('visible')
    for tag in ('smol','qwen'):
        key='cz-'+tag
        n=a[key]['observed']
        q=a[key]['a2']['base']
        e=a[key]['a8']['base']
        assert n==192 and not q['tie'][0] and q['witness_gaps'][0]>0
        vk=v[key+'.json.gz']['events']
        for field in ('double','cycle','reject'):
            r=vk['base_'+field]
            assert r['n']==r['visible']==(e if field=='reject' else q)[field][0]
        print(key,'n, double, cycle, changed, reject',n,q['double'][0],q['cycle'][0],q['flip'][0],e['reject'][0])
    q=a['db-smol']
    first=q['db']['base'];hits=first['eligible_only']['changed']
    assert hits[0]==sum(first['eligible_changed_steps'])==v['db-smol.json.gz']['events']['base_changed']['visible']
    assert hits[0]==q['controls_db_conditional']['changed']['removed']
    assert not q['controls_db_conditional']['changed']['added']
    assert first['indistinguishable_trace_loss']==hits[0]/(2*hits[1])
    u=read('frontier_smol')
    assert u['all']['n']==u['all']['count_match']==first['eligible'][1]
    assert u['eligible']['count_match']==hits[1]
    print('DB, changed among eligible',*hits[:2])
    for tag in ('smol','qwen'):
        data=read('vocab_'+tag)
        for group in data['groups'].values():
            for kind,summary in group.items():
                assert summary['n']==summary['same_bound']
                assert summary['n']==data['length']-(data['excluded'] if kind=='ordinary' else 0)
                for k in ('v_projection_lower','exact_scale','raw_scale'):
                    x=summary[k]
                    assert x['n']==sum(x['histogram'].values())
                    assert x['multi']==sum(n for num,n in x['histogram'].items() if int(num)>1)
                assert summary['v_projection_lower']==summary['exact_scale']
        z=data['groups']['DD']['ordinary']['exact_scale']
        print('DD static first V',tag,z['multi'],z['n'])
    m=read('dc');g=read('dependency')
    assert m['setup']['g_hash']==g['aligned']['graph_hash']
    assert not g['aligned']['possible_logit_edges'] and not g['aligned']['possible_kv_edges']
    assert g['aligned']['unchanged_old_prefix']==60
    assert g['one_shared']['possible_logit_edges']==28
    assert m['count']==96 and m['possible_candidates_per_state']==m['vocabulary']**7
    d=m['arms']['aligned']
    assert d['kv_changed']==[0,8*m['count']*m['kv_per_row']]
    assert d['logit_changed']==[0,8*m['count']*m['vocabulary']]
    assert d['exact_positions']==m['count']*8
    for key,arm in m['arms'].items():
        assert arm['reject'][0]==sum(arm['first_mismatch'])
        if arm['reject'][0]:
            assert arm['reject'][0]==v['dc-smol.json.gz']['events'][key+'_reject']['n']
    print('DC mismatched logits, new KV',d['logit_changed'],d['kv_changed'])
    t=read('mass')
    for tag in ('smol','qwen'):
        for k,r in t[tag]['margin_bound']['strict'].items():
            assert r==a['cz-'+tag]['a2']['base'][k][0]
    best=max(x['trillionths'] for x in t['smol']['proofs'] if x['temperature']==1)
    assert best>1010000000000
    print('DG lower bound',best,'/ 10^12')
    app=read('dd')
    assert app['complete'] and app['n']==384
    b=app['arms']['base']
    assert sum(b['direction'].values())==b['eligible']['switch']
    assert b['eligible']['switch']==app['common']['switch']['removed']
    print('DD changed, eligible, all',b['eligible']['switch'],b['all']['eligible'],app['n'])
    br=read('de')
    for t,d in br['threshold'].items():
        for measure in d.values():
            assert sum(measure['histogram'].values())==br['at_least_16']
    print('DE observed, planned',br['n'],br['planned'])
    print('Stored summaries agree.')


if __name__=='__main__':main()
