"""Independent audit of CZ/DA/DB logs. No neural forward pass.

Reads parent logs and the public LAMBADA file. Outputs aggregate metrics and
document numbers of direct witnesses without strings or token IDs. Working path:
indexbridge. This script neither imports parent code nor requests network access.
"""
from pathlib import Path
from collections import Counter,defaultdict
import os,sys,struct,gzip,json,statistics,math,hashlib
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
import pyarrow.parquet as pq

CATALOG=json.loads(Path('../intsafe/decoder_files.json').read_text())
CACHE=Path('../cache/cq')
DATA=Path('../data')
METRIC_TOKEN_FIELDS=('token','second','hash','gap')
THRESHOLDS=(0,.0001,.001,.01,.1)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_file(path,wanted,large=False):
    _,size,digest=wanted
    assert path.stat().st_size==size
    if not large or '--full' in sys.argv:
        h=hashlib.sha256()
        with path.open('rb') as f:
            while True:
                buf=f.read(4<<20)
                if not buf:break
                h.update(buf)
        assert h.hexdigest()==digest


def docs():
    path=CACHE.parent/'native/lambada.parquet'
    verify_file(path,CATALOG['data'])
    texts=pq.ParquetFile(path).read(columns=['text'],use_threads=False).column('text').to_pylist()
    order=sorted(range(len(texts)),key=lambda i:sha(f'CZ26/{i}'.encode()))
    return [(i,texts[i]) for i in order]


def select(tag,ordered,limit=224):
    files=CATALOG[tag]['files']
    def path(name):
        return CACHE/(tag+'-'+name.split('/')[-1])
    for key in ('config.json','tokenizer.json','onnx/model_int8.onnx'):
        if path(key).exists():verify_file(path(key),files[key],key.endswith('.onnx'))
        elif key.endswith('.onnx') and '--full' not in sys.argv:continue
        else:raise FileNotFoundError(path(key))
    tokenizer=Tokenizer.from_file(str(path('tokenizer.json')))
    cfg=json.loads(path('config.json').read_text())
    ban=set(tokenizer.get_added_tokens_decoder())
    eos=cfg.get('eos_token_id')
    ban.update(eos if isinstance(eos,list) else [eos])
    ban.discard(None)
    extra=set(ban)
    bos=cfg.get('bos_token_id')
    if bos is not None:extra.add(bos)
    candidates=defaultdict(set)
    rows=[]
    for i,text in ordered:
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        if len(ids)<40:continue
        ids=ids[:40]
        digest=sha(struct.pack('<40i',*ids))
        prefix=sha(struct.pack('<32i',*ids[:32]))
        candidates[prefix].add(i)
        rows.append((i,digest,prefix,any(t in extra for t in ids[:32]),any(t in extra for t in ids[32:39])))
        if len(rows)>=limit:break
    test=rows[32:224]
    assert len(test)==192
    width=cfg['num_key_value_heads']*cfg.get('head_dim',cfg['hidden_size']//cfg['num_attention_heads'])
    return rows,extra,dict(selected=192,external_pad=len(extra-ban),
        special_prefix=sum(a[3] for a in test),special_gold_suffix=sum(a[4] for a in test),
        repeated_prefixes=192-len({a[2] for a in test}),
        overlap_pilot_prefixes=len({a[2] for a in test}&{a[2] for a in rows[:32]}),
        kv_width=width,kv_blocks=2*cfg['num_hidden_layers'],
        weights_checked='--full' in sys.argv)


def wilson(a,b):
    if b==0:return [a,b,None,None,None]
    z=1.959963984540054
    x=a/b
    center=(x+.5*z*z/b)/(1+z*z/b)
    half=z*math.sqrt(x*(1-x)/b+.25*z*z/b**2)/(1+z*z/b)
    return [int(a),b,*map(lambda x:round(100*x,5),(x,max(0.,center-half),min(1.,center+half)))]


def rate(rows,key):
    return wilson(sum(int(bool(r[key])) for r in rows),len(rows))


def quantiles(x):
    v=sorted(x)
    return [min(v),statistics.median(v),max(v)] if v else None


def pair(before,after,endpoint):
    keys=sorted(set(before)&set(after));a=[before[i][endpoint] for i in keys];b=[after[i][endpoint] for i in keys]
    off=sum(bool(s) and not t for s,t in zip(a,b))
    on=sum(not s and bool(t) for s,t in zip(a,b))
    d=off+on
    p=min(1.,2*sum(math.comb(d,j) for j in range(min(off,on)+1))/(2**d))
    return dict(n=len(keys),start=sum(a),end=sum(b),removed=off,added=on,
        relative_reduction=None if not sum(a) else 1-sum(b)/sum(a),exact_p=p)


def collect(two):
    out=two['outputs']
    q=[x['candidate'] for x in out]
    f=[x['token'] for x in out]
    assert len(q)==len(set(q))==3
    fixed=[i for i in range(3) if q[i]==f[i]]
    cycles=[(i,j) for i in range(3) for j in range(i) if q[i]==f[j] and q[j]==f[i]]
    assert sorted(q[i] for i in fixed)==two['fixed']
    assert sorted(sorted((q[i],q[j])) for i,j in cycles)==two['cycles']
    if two['repeated'] is not None:assert two['repeated']==[x['hash'] for x in reversed(out)]
    if len(fixed)>1 or cycles:assert two['repeated'] is not None
    return q,f,fixed,cycles


def compare_two(r,two,ban,before_special):
    q,f,fix,cyc=collect(two)
    assert q==r['candidates']
    ser=r['serial'][0]
    assert q[0]==ser['token']
    if ser['gap']>0:assert q[1]==ser['second']
    outs=two['outputs']
    if len(fix)>1:assert len(set(f))>=2
    if cyc:assert len(set(f))>=2
    zero=set(fix if len(fix)>1 else [])|set(i for c in cyc for i in c)
    witness=[outs[i]['gap'] for i in zero]
    # Hash equality of an identical-shaped float vector requires exact equality
    # of its numerical output and greedy choice, including the tie rule.
    groups=defaultdict(set)
    for v in outs:
        assert v['gap']>=0
        groups[v['hash']].add((v['token'],v['second'],v['gap']))
        if v['hash']==ser['hash']:
            assert not v['linf'] and not v['tv']
        if v['token']!=ser['token']:
            assert 2*v['linf']+1e-10>=ser['gap']+v['gap']
    assert all(len(s)==1 for s in groups.values())
    return dict(flip=len(set(f))>1,drift=len(groups)>1,fail_serial=q[0]!=f[0],
        any_wrong=any(i!=q[0] for i in f),gap_witness=min(witness) if witness else None,
        double=len(fix)>1,cycle=bool(cyc),triple=len(fix)==3,
        strict_pair=len(fix)>1 and all(outs[i]['gap']>0 for i in fix),
        no_fixed=not fix,off_pair=any(i not in q for i in f),
        fork_excluding_serial=len(fix)>1 and 0 not in fix,
        witness_special=bool({r['a'],*(q[i] for i in zero)}&ban) or before_special,
        special=bool({r['a'],*q,*f}&ban) or before_special,
        tie=any(not x['gap'] for x in outs),serial_tie=not ser['gap'],
        min_gap=min(x['gap'] for x in outs),
        aligned0=outs[0]['hash']==ser['hash'],
        distance_min=min(x['linf'] for x in outs),
        cost=sum(two['seconds'])/len(outs))


def compare_eight(r,test,ban,before_special,gold_special):
    seq=r['serial'];par=test['oracle'];alt=test['alternative']
    assert len(seq)==len(par)==8
    for s,t in zip(seq,par):
        assert s['gap']>=0 and t['gap']>=0 and t['linf']>=0 and 0<=t['tv']<=1.000000001
        if s['hash']==t['hash']:
            assert not t['linf'] and not t['tv'] and s['token']==t['token']
        if s['token']!=t['token']:
            assert 2*t['linf']+1e-10>=s['gap']+t['gap']
    diff=[s['token']!=t['token'] for s,t in zip(seq,par)]
    if alt['token']!=par[0]['token']:
        assert 2*alt['linf']+1e-10>=alt['gap']+par[0]['gap']
    first=next((i+1 for i,e in enumerate(diff[:7]) if e),None)
    strict=before_special or bool({r['a'],*(e['token'] for e in seq+par)}&ban)
    return dict(flip=alt['token']!=par[0]['token'],drift=alt['hash']!=par[0]['hash'],
        alt_linf=alt['linf'],alt_tv=alt['tv'],alt_tie=alt['gap']==0,
        reject=any(diff[:7]),first=first,first_wrong=diff[0],bonus=diff[7],
        bonus_only=not any(diff[:7]) and diff[7],arbitrary_mismatch=any(diff),
        gap_at_reject=None if first is None else min(seq[first-1]['gap'],par[first-1]['gap']),
        count_mismatch=sum(diff),identical=sum(s['hash']==t['hash'] for s,t in zip(seq,par)),
        width_bad=sum(t['linf']>.001 for t in par),maximum=max(t['linf'] for t in par),
        start_bad=par[0]['linf']>.001,start_exact=par[0]['hash']==seq[0]['hash'],
        late_jump=par[0]['linf']<=.001 and any(t['linf']>.001 for t in par[1:]),
        first_drift=next((i+1 for i,t in enumerate(par) if t['linf']>.001),None),
        cost=test['seconds'],serial_time=sum(r['reference']),
        special=strict,alternative_special=strict or gold_special or alt['token'] in ban,
        tie=any(e['gap']==0 for e in seq+par))


def summarize_two(data):
    zz=list(data.values());z=[r for r in zz if not r['special']]
    keys=('flip','drift','fail_serial','any_wrong','double','cycle','triple','strict_pair','no_fixed',
          'off_pair','fork_excluding_serial','special','tie','serial_tie','aligned0')
    out={key:rate(zz,key) for key in keys}
    out.update(ordinary={k:rate(z,k) for k in ('flip','double','cycle','fail_serial')},
        robust_flip={str(t):sum(r['flip'] and r['min_gap']>t for r in zz) for t in THRESHOLDS},
        witness_gaps=quantiles(r['gap_witness'] for r in zz if r['gap_witness'] is not None),
        witness_records=[dict(document=i,double=v['double'],cycle=v['cycle'],gap=v['gap_witness'],
                               special=v['witness_special']) for i,v in data.items() if v['double'] or v['cycle']],
        median_s=statistics.median(v['cost'] for v in zz))
    return out


def summarize8(data):
    zz=list(data.values());z=[r for r in zz if not r['alternative_special']]
    keys=('flip','drift','reject','first_wrong','bonus','bonus_only','arbitrary_mismatch','late_jump','special',
          'alternative_special','tie','alt_tie','start_bad','start_exact')
    out={k:rate(zz,k) for k in keys}
    out.update(ordinary={key:rate(z,key) for key in ('flip','drift','reject','bonus_only')},
        alternate_linf=quantiles(r['alt_linf'] for r in zz),
        rejected_gaps=quantiles(r['gap_at_reject'] for r in zz if r['reject']),
        first_mismatch=[sum(r['first']==i for r in zz) for i in range(1,8)],
        first_over_atol=[sum(r['first_drift']==i for r in zz) for i in range(1,9)],
        robust_reject={str(t):sum(r['reject'] and r['gap_at_reject']>t for r in zz) for t in THRESHOLDS},
        mismatch_positions=sum(r['count_mismatch'] for r in zz),exact_positions=sum(r['identical'] for r in zz),
        positions_over_atol=sum(r['width_bad'] for r in zz),positions=8*len(zz),
        max_linf=max(r['maximum'] for r in zz),sum_s=sum(r['cost'] for r in zz),
        median_s=statistics.median(r['cost'] for r in zz),sum_serial_s=sum(r['serial_time'] for r in zz))
    return out


def compare_db(r,key,counter,ban,earlier,shape):
    a,b,c,t=(r[j] for j in ('a','b','c','r'))
    assert t==r['serial']['token'] and b==r['serial']['second'] and len({b,c,t})==3
    arm=r['arms'][key]
    first,second=arm['trials']
    assert (first['query'],second['query'])==(b,c)
    K=arm['retained']
    d=K['layers'];width=shape['kv_width']
    assert K['length']==33 and len(d)==shape['kv_blocks']
    assert sum(d)==K['changed'] and all(0<=i<=width for i in d)
    present=first['kv']!=second['kv']
    assert present==bool(K['changed'])==(K['first'] is not None)
    if present:
        i=next(n for n,v in enumerate(d) if v)
        assert K['first']=='past_key_values.'+str(i//2)+'.'+('key' if i%2==0 else 'value')
    else:assert K['maximum']==0
    assert [first['kv']!=r['clean'],second['kv']!=r['clean']]==list(map(bool,arm['from_clean']))
    X=first['pred']['token'];Y=second['pred']['token']
    eligible=X==Y==t
    assert eligible==arm['eligible']
    assert eligible or 'steps' not in arm
    if counter and key in counter['arms'] and 'two' in counter['arms'][key]:
        primary=counter['arms'][key]['two']['outputs']
        assert counter['candidates']==[t,b,c] and counter['serial'][0]==r['serial']
        for u,w in zip((first,second),primary[1:]):
            assert u['query']==w['candidate']
            assert all(u['pred'][j]==w[j] for j in METRIC_TOKEN_FIELDS)
    result=dict(eligible=eligible,cache=present,any_clean=not all(arm['from_clean']),
                both_clean=not any(arm['from_clean']),cells=sum(d),cache_max=K['maximum'],
                first_layer=(K['first'] or '').split('.')[1] if K['first'] else None,
                full_cells=sum(d)==width*len(d),zero_gap=not min(first['pred']['gap'],second['pred']['gap'],r['serial']['gap']),
                changed=False,steps=0,drift=False,
                special=bool({a,b,c,t}&ban) or earlier,
                offer_s=(first['time']+second['time'])/2,redo_s=r['times'][1],special_before=bool({a,b,c,t}&ban) or earlier)
    if not eligible:return result
    assert arm['reset'][0]==arm['reset'][1]
    if counter:
        assert arm['reset'][0]==counter['serial'][1]
    steps=arm['steps']
    assert 1<=len(steps)<=4
    word=t
    first_clean=None
    clean_both_wrong=None
    on_clean=True
    for n,z in enumerate(steps):
        assert z['word']==word
        left=z['left'];right=z['right']
        gone=left['token']!=right['token']
        if not present:assert left['hash']==right['hash']
        if gone:
            assert n==len(steps)-1
            assert left['hash']!=right['hash']
            assert 2*right['linf']+1e-10>=left['gap']+right['gap']
        if counter and on_clean:
            baseline=counter['serial'][n+1]['token']
            if baseline!=left['token'] or baseline!=right['token']:
                first_clean=n+1
                clean_both_wrong=baseline!=left['token'] and baseline!=right['token']
                on_clean=False
        result['special']|=bool({left['token'],right['token']}&ban)
        result['zero_gap']|=min(left['gap'],right['gap'])==0
        word=left['token']
    assert gone==arm['changed']
    if gone:
        assert present
        again=arm['reversed']
        assert again['tests']==[second['pred']['hash'],first['pred']['hash']]
        assert again['kv']==[second['kv'],first['kv']]
        assert again['out']==[[s['right']['hash'],s['left']['hash']] for s in steps]
    else:assert len(steps)==4
    first_step=steps[0]
    left,right=first_step['left'],first_step['right']
    reset=arm['reset'][0]
    result.update(changed=gone,steps=len(steps),drift=left['hash']!=right['hash'],
        drift_vs_reset=left['hash']!=reset['hash'] or right['hash']!=reset['hash'],
        both_exact_reset=left['hash']==right['hash']==reset['hash'],
        initial_linf=right['linf'],initial_tv=right['tv'],
        max_tv=max(step['right']['tv'] for step in steps),
        clean_any=first_clean is not None,clean_both_at_first=bool(clean_both_wrong),
        clean_first=first_clean,has_reference=counter is not None,
        first_changed=gone and len(steps)==1,terminal_linf=steps[-1]['right']['linf'],
        changed_gap=min(steps[-1]['left']['gap'],steps[-1]['right']['gap']) if gone else None,
        decision_gap=min(first['pred']['gap'],second['pred']['gap']))
    return result


def summarize_db(data):
    allrows=list(data.values())
    zz=[v for v in allrows if v['eligible']]
    ref=[v for v in zz if v['has_reference']]
    ords=[v for v in zz if not v['special']]
    x={key:rate(allrows,key) for key in ('eligible','cache','any_clean','both_clean','changed','full_cells')}
    x['eligible_only']={key:rate(zz,key) for key in ('cache','full_cells','both_clean','changed','first_changed','drift',
                        'drift_vs_reset','both_exact_reset','special','special_before','zero_gap')}
    x['ordinary_only']={key:rate(ords,key) for key in ('cache','changed','first_changed')}
    x['cz_link']={key:rate(ref,key) for key in ('clean_any','clean_both_at_first')}
    x.update(indistinguishable_earliest_loss=sum(v['first_changed'] for v in zz)/(2*len(zz)) if zz else None,
        indistinguishable_trace_loss=sum(v['changed'] for v in zz)/(2*len(zz)) if zz else None,
        indistinguishable_mean_tv=sum(v['initial_tv'] for v in zz)/(2*len(zz)) if zz else None,
        eligible_changed_steps=[sum(v['changed'] and v['steps']==n for v in zz) for n in range(1,5)],
        first_change_from_cz=[sum(v['clean_first']==n for v in ref) for n in range(1,5)],
        success_cells=quantiles(v['cells'] for v in zz),
        first_layer=sorted(Counter(v['first_layer'] if v['first_layer'] is not None else 'same' for v in zz).items()),
        eligible_first_linf=quantiles(v['initial_linf'] for v in zz),
        eligible_first_tv=quantiles(v['initial_tv'] for v in zz),
        changed_margin=quantiles(v['changed_gap'] for v in zz if v['changed']),
        robust_changed={str(t):sum(v['changed'] and v['changed_gap']>t for v in zz) for t in THRESHOLDS},
        offer_s=sum(v['offer_s'] for v in zz),redo_s=sum(v['redo_s'] for v in zz),
        extra_work_ratio=sum(v['redo_s'] for v in zz)/sum(v['offer_s'] for v in zz) if zz else None,
        witnesses=[dict(document=i,steps=v['steps'],min_margin=v['changed_gap'],decision_gap=v['decision_gap'],
            cells=v['cells'],first_clean_divergence=v['clean_first'],special=v['special'],first_tv=v['initial_tv'],
            terminal_linf=v['terminal_linf']) for i,v in data.items() if v['changed']])
    return x


def paired_cz(arms):
    out={}
    for x,y in [('base','local'),('base','common'),('common','local'),('base','ragged'),('local','ragged')]:
        if not arms.get(x) or not arms.get(y):continue
        one,two=arms[x],arms[y]
        rows=sorted(set(one)&set(two))
        if not rows:continue
        outcomes={}
        for key in ('flip','drift','double','cycle','reject','first_wrong','bonus_only','fail_serial','late_jump','start_bad'):
            if key in one[rows[0]]:outcomes[key]=pair(one,two,key)
        out[x+'_'+y]=outcomes
    return out


def brief(rows):
    return {k:v[0] for k,v in rows.items() if isinstance(v,list) and len(v)==5 and isinstance(v[0],int)}


def run():
    ordered=docs()
    entries=sorted(p for key in ('cz','db','da') for p in (DATA/(key+'local')).glob(key+'-*.json.gz'))
    records={}
    used=set()
    for path in entries:
        d=json.loads(gzip.decompress(path.read_bytes()))
        if path.name.startswith('cz-') and 'pilot' in path.name:
            assert d['start']==0 and len(d['runs'])<=32
        else:assert d['start']==32
        assert d['model']==CATALOG[d['tag']] and d['flag']
        assert len(d['runs'])<=d['count']
        if d['complete']:assert len(d['runs'])==d['count']
        if d['runs']:
            records[path.name.removesuffix('.json.gz')]=d;used.add(d['tag'])
    selection={tag:select(tag,ordered) for tag in sorted(used)}
    result=dict(metadata={t:selection[t][2] for t in sorted(used)},measurements={})
    pilot=set()
    for label,d in records.items():
        spec,ban,shape=selection[d['tag']]
        if 'special' in d:assert set(d['special'])<=ban
        if 'extra_ids' in d:assert set(d['extra_ids'])<=ban
        for j,r in enumerate(d['runs']):
            i,h,p,*_=spec[d['start']+j]
            assert i==r['document'] and h==r['ids_digest']
            assert len(r['digest'])==64
            if 'pilot' in label:pilot.add((d['tag'],p))
    for label,d in records.items():
        rows=d['runs'];tag=d['tag']
        if 'pilot' in label:continue
        typ=label.split('-')[0]
        spec,ban,shape=selection[tag]
        info=dict(finished=d['complete'],planned=d['count'],observed=len(rows),host=d['cpu']['model'],
            ort=d['version'],threads=d['threads'],a2={},a8={},db={})
        cz=records.get('cz-'+tag)
        same_env=cz and all(d[k]==cz[k] for k in ('cpu','version','threads','flag','tag','model','start'))
        if cz:assert same_env
        info['matches_reference_environment']=bool(same_env)
        lookup={r['document']:r for r in cz['runs']} if same_env else {}
        pairs2=defaultdict(dict);pairs8=defaultdict(dict);branches=defaultdict(dict)
        for j,r in enumerate(rows):
            i,_,prefix,before,gold=spec[d['start']+j]
            assert (tag,prefix) not in pilot
            c=lookup.get(i)
            if c:
                assert r['a']==c['a'] and r['digest']==c['digest'] and r['ids_digest']==c['ids_digest']
                assert r['serial']==(c['serial'][0] if typ=='db' else c['serial'])
            if typ=='cz':
                for arm,ctrl in r['arms'].items():
                    if 'two' in ctrl:pairs2[arm][i]=compare_two(r,ctrl['two'],ban,before)
                    if 'eight' in ctrl:pairs8[arm][i]=compare_eight(r,ctrl['eight'],ban,before,gold)
            elif typ=='da':
                pairs8['ragged'][i]=compare_eight(r,r['ragged'],ban,before,gold)
                if c:
                    for arm in ('local','base'):
                        if 'eight' in c['arms'].get(arm,{}):
                            pairs8[arm][i]=compare_eight(c,c['arms'][arm]['eight'],ban,before,gold)
            elif typ=='db':
                for key in r['arms']:
                    branches[key][i]=compare_db(r,key,c,ban,before,shape)
            else:raise ValueError(label)
        print(label,len(rows),'of',d['count'],'complete',d['complete'],flush=True)
        if typ=='cz':
            def hashes(ctrl):
                return [u['hash'] for u in ctrl['two']['outputs']+ctrl['eight']['oracle']+[ctrl['eight']['alternative']]]
            duplicate_pairs=[]
            for row in rows:
                if set(row['arms'].get('common',{}))=={'two','eight'}:
                    plain=hashes(row['arms']['base'])
                    changed=hashes(row['arms']['common'])
                    assert len(plain)==len(changed)==12
                    duplicate_pairs.extend(zip(plain,changed))
            if duplicate_pairs:
                info['control_hashes']=dict(compared=len(duplicate_pairs),equal=sum(a==b for a,b in duplicate_pairs))
            fresh=set()
            for rep in d['checks']:
                row=rows[rep['row']]
                assert rep['document']==row['document'] and rep['serial'] and rep['match']
                assert rep['document'] not in fresh
                fresh.add(rep['document'])
                assert rep['data']['outputs']==row['arms']['base']['two']['outputs'][::-1]
                collect(rep['data'])
            info['fresh_session']={k:sum(v[k] and i in fresh for i,v in pairs2['base'].items()) for k in ('double','cycle')}
        for arm,q in pairs2.items():
            val=summarize_two(q);info['a2'][arm]=val
            print('  two',arm,len(q),*[val[k][0] for k in ('double','cycle','flip','fail_serial','tie','special')],flush=True)
        for arm,q in pairs8.items():
            val=summarize8(q);info['a8'][arm]=val
            print('  eight',arm,len(q),*[val[k][0] for k in ('flip','drift','reject','bonus_only','tie','special')],val['positions_over_atol'],val['exact_positions'],flush=True)
        if pairs2:info['controls2']=paired_cz(pairs2)
        if pairs8:info['controls8']=paired_cz(pairs8)
        for arm,q in branches.items():
            val=summarize_db(q);info['db'][arm]=val
            print('  ghost',arm,len(q),brief(val['eligible_only']),brief(val['cz_link']),flush=True)
        if 'base' in branches and 'local' in branches:
            A,B=branches['base'],branches['local']
            info['controls_db']={key:pair(A,B,key) for key in ('eligible','cache','both_clean')}
            a={i:v for i,v in A.items() if v['eligible'] and B[i]['eligible']}
            b={i:B[i] for i in a}
            info['controls_db_conditional']={key:pair(a,b,key) for key in ('cache','changed','drift','clean_any','both_exact_reset')}
        result['measurements'][label]=info
    if all('cz-'+tag in records for tag in ('smol','qwen')):
        C=[]
        for tag in ('smol','qwen'):
            C.append({r['document']:r for r in records['cz-'+tag]['runs']})
        common=sorted(set(C[0])&set(C[1]))
        overlaps={}
        for arm in ('base','local'):
            labels=[i for i in common if all('two' in c[i]['arms'].get(arm,{}) for c in C)]
            if not labels:continue
            outcomes={}
            for key in ('double','cycle','flip'):
                sets=[]
                for c in C:
                    truth=set()
                    for i in labels:
                        _,f,fix,cyc=collect(c[i]['arms'][arm]['two'])
                        if dict(double=len(fix)>1,cycle=bool(cyc),flip=len(set(f))>1)[key]:
                            truth.add(i)
                    sets.append(truth)
                outcomes[key]=dict(smol=len(sets[0]),qwen=len(sets[1]),both=len(sets[0]&sets[1]))
            overlaps[arm]=dict(n=len(labels),outcomes=outcomes)
        result['common_documents']=overlaps
        paired_cases={}
        for i in common:
            states=[c[i]['arms']['base']['two'] for c in C]
            if all(len(x['fixed'])>=2 for x in states):kind='double'
            elif all(x['cycles'] for x in states):kind='cycle'
            else:continue
            u=[]
            for tag,c,t in zip(('smol','qwen'),C,states):
                tok=Tokenizer.from_file(str(CACHE/(tag+'-tokenizer.json')))
                doc=next(text for row,text in ordered if row==i)
                ids=tok.encode(doc,add_special_tokens=False).ids
                witness=t['fixed'] if kind=='double' else t['cycles'][0]
                u.append((tok.decode(ids[:32]),tok.decode([c[i]['a']]),{tok.decode([k]) for k in witness}))
            x,y=u
            paired_cases[i]=dict(kind=kind,same_text_context=x[0]==y[0],same_a=x[1]==y[1],
                same_pair=x[2]==y[2],common_candidate_text_count=len(x[2]&y[2]))
        result['cross_model_witnesses']=paired_cases
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    dest=Path('review_ghost.json')
    out=run()
    dest.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
