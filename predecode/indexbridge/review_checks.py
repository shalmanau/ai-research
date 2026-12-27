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
    dh=read('dh_empirical')
    aa=dh['base']
    for k in ('hull','hullplus'):
        assert aa[k]['dual_robust']['positive']==92
        assert aa[k]['dual_robust']['above_001']==29
        assert aa[k]['unresolved_001']==1 and aa[k]['best_upper']['above_001']==30
        assert not dh['aligned'][k]['dual']['positive']
    box=read('dh_box')['base']
    assert aa['n']==96==box['positive_robust']+box['robust_unit']
    assert box['positive_robust']==aa['hull']['coarse_robust']['positive']
    assert dh['aligned']['step_equal']==3*aa['n']
    print('DH beyond all four forecasts',aa['hullplus']['dual_robust']['positive'],'of',aa['n'])
    print('DH above 0.01, lower and upper counts',aa['hullplus']['dual_robust']['above_001'],aa['hullplus']['best_upper']['above_001'])
    frames=read('dependency_frames')
    for tag in ['qwen','medium','smol']:
        checks=read('dependency_'+tag)
        n=checks['width'];G=checks['checks']
        assert G['aligned']['possible_kv_edges']==G['aligned']['possible_logit_edges']==0
        assert G['one_shared']['possible_kv_edges']==0 and G['one_shared']['possible_logit_edges']==n*(n-1)//2
        assert G['base']['possible_kv_edges']==G['base']['unchanged_old_prefix']*n*(n-1)//2
        assert checks['lengths'][2]==checks['lengths'][1]-checks['lengths'][0]+1
    V=frames['vocabularies']['medium']['n']
    assert V==49152 and frames['DI']['conditional_pairs']==192*V and frames['DI']['known_hashes']==192*8
    q=frames['DJ']
    assert q['saved_positions']==2*q['kept']+q['nonterminal_rejections']+q['final_single']==16*96
    assert q['calls']==q['saved_positions']-q['kept'] and q['fixed_pairs']==q['calls']*V
    assert frames['DC']['logit_cells']==96*8*151936
    print('DI first vectors, direct and conditional',frames['DI']['known_hashes'],frames['DI']['conditional_pairs'])
    di=read('forced')
    for val in ('1.0','0.8','0.5'):
        z=di[val]
        assert z['unrestricted_above']<=z['restricted_above']<=z['n']==192
        assert z['restricted_above']-z['unrestricted_above']<=z['restricted_strict']
    print('DI primary >0.01',di['1.0']['unrestricted_above'],'of',di['1.0']['n'])
    assert read('batch_overlap')=={'smol':128,'qwen':64,'intersection':0}
    assert read('batch_compare')['documents']['rows']==7*(128+64)
    assert read('batch_compare')['summary']['rows']==7*2
    for tag,n,L,changes,first in [('smol',128,16,119,48),('qwen',64,8,54,26)]:
        cells=read('batch_compare')['cells_per_assignment_'+tag]
        vocab,kv_width=(49152,11520) if tag=='smol' else (151936,6144)
        assert cells['rows']==n*(31+L)
        assert cells['logits']==vocab*cells['rows'] and cells['kv']==kv_width*cells['rows']
        g=read('batch_'+tag)
        assert g['decode_histories']==list(range(32,31+L))
        for phase in ('prefill','decode'):
            for mode,count in [('base',56),('conditioned',0),('swap',2),('fixed',0)]:
                a=g[mode][phase]
                assert a['cross_logit_edges']==count and a['cross_kv_edges']==count*a['cache_tensors']
        a=read('batch_result_'+tag)
        assert a['complete'] and a['n']==n==a['number_paired'] and a['positions_per_request']==L
        assert a['changed_masks_consistent'] and a['fixed_matches_serial'] and not any(a['uncoded'].values())
        for way in ('changed_by_slot','changed_by_group','changed_by_shifted_group'):
            assert sum(a[way])==changes
        z=a['pairs']['base2-base']
        assert z['first_diff_at_1']==a['first_visible_only']==first
        assert z['clean']==z['full_visible']==z['visible']==changes
        assert z['kv_steps']==z['logits_steps']==n*L
        for way in ('fixed-serial','fixed2-serial','fixed2-fixed'):
            z=a['pairs'][way]
            assert z['visible']==z['words']==z['logits_steps']==z['kv_steps']==0
        speed=a['speeds']['all']['fixed']
        assert (speed['ci'][0]>1)==(tag=='smol')
        print('DL',tag,'changed',changes,'of',n,'fixed',0,'time ratio',round(speed['ratio'],3))
    print('Stored summaries agree.')


if __name__=='__main__':main()
