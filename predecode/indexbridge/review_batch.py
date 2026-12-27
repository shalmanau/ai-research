"""Reconstruct DL assignments and decode the stored output IDs independently.
No model execution and no network access. No text is written to the report.
The --partial mode reports matched subsets and does not overwrite final results.
"""
from pathlib import Path
import os,json,sys,gzip,hashlib,random,math,struct,unicodedata
from collections import Counter
from statistics import median
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
import pyarrow.parquet as pq

CAT=json.loads(Path('../intsafe/decoder_files.json').read_text())
CACHE=Path('../cache/cq')
SPECS=dict(smol=(640,128,16),qwen=(768,64,8))
GROUPS=('serial','base','fixed','base2','fixed2')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(path,info):
    b=path.read_bytes()
    assert len(b)==info[1] and sha(b)==info[2]
    return b


def packed(x,kind):
    return struct.pack('<'+str(len(x))+kind,*x)


def sample(tag):
    start,n,L=SPECS[tag]
    cfg=CAT[tag]['files']
    tok=Tokenizer.from_str(read(CACHE/(tag+'-tokenizer.json'),cfg['tokenizer.json']).decode())
    settings=json.loads(read(CACHE/(tag+'-config.json'),cfg['config.json']))
    eos=settings['eos_token_id']
    if not isinstance(eos,list):eos=[eos]
    path=CACHE.parent/'native/lambada.parquet'
    read(path,CAT['data'])
    text=pq.ParquetFile(path).read(columns=['text'],use_threads=False).column('text').to_pylist()
    order=sorted(range(len(text)),key=lambda i:sha(f'CZ26/{i}'.encode()))
    items=[]
    for i in order:
        ids=tok.encode(text[i],add_special_tokens=False).ids
        if len(ids)<40:continue
        items.append((i,ids[:32]))
        if len(items)==start+n:break
    now=items[start:]
    assert len(now)==n and len(set(tuple(x[1]) for x in now))==n
    before=set(tuple(x[1]) for x in items[:start])
    return now,tok,eos,settings['vocab_size'],sum(tuple(r[1]) in before for r in now)


def normalize(s):
    return ''.join(k for k in unicodedata.normalize('NFKC',s).casefold() if k.isalnum())


def timing(a,b,n=20000):
    assert len(a)==len(b) and min(a)>0 and min(b)>0
    rng=random.Random(920047)
    s=len(a)
    def ratio(seq):return sum(a[i] for i in seq)/sum(b[i] for i in seq)
    boots=sorted(ratio(rng.choices(range(s),k=s)) for _ in range(n))
    omit=[ratio([i for i in range(s) if i!=k]) for k in range(s)] if s>1 else []
    return dict(reference=sum(a),seconds=sum(b),ratio=sum(a)/sum(b),ci=[boots[n//40],boots[-n//40-1]],
                leave_one=[min(omit),max(omit)] if omit else None,groups_fast=sum(x>y for x,y in zip(a,b)),groups=s,
                median_ratio=median(x/y for x,y in zip(a,b)))


def decoded(u,ids,tok,eos,V,L):
    words=u['words']
    assert len(words)==len(u['logits'])==len(u['kv'])==L
    assert min(words)>=0 and max(words)<V
    assert u['ids_digest']==sha(packed(ids,'q'))
    stop=next((k for k in range(L) if words[k] in eos),L)
    assert u['stop']==stop
    kept=words[:stop]
    vis=tok.decode(kept,skip_special_tokens=True)
    full=tok.decode(ids+kept,skip_special_tokens=True)
    assert u['natural']==sha(packed(kept,'i')) and u['visible']==sha(vis.encode())
    for h in u['logits']+u['kv']:assert len(h)==64 and set(h)<=set('0123456789abcdef')
    return dict(**u,full_visible=full,clean=normalize(full),clean_only=normalize(vis),
                chars=len(vis),rendered=vis)


def compare(left,right):
    common=sorted(set(left)&set(right))
    out=Counter(n=len(common))
    for i in common:
        a,b=left[i],right[i]
        for field in ('visible','natural','words','full_visible','clean','clean_only','rendered'):
            out[field]+=int(a[field]!=b[field])
        for field in ('kv','logits'):
            t=[x!=y for x,y in zip(a[field],b[field])]
            out[field+'_first']+=int(t[0]);out[field+'_steps']+=sum(t);out[field+'_any']+=int(any(t))
        j=next((k for k,(x,y) in enumerate(zip(a['words'],b['words'])) if x!=y),None)
        if j is not None:
            out['first_diff_at_'+str(j+1)]+=1
            if a['logits'][j]==b['logits'][j]:raise RuntimeError('same logits, different token')
        out['both_no_eos']+=int(len(a['words'])==a['stop']==b['stop'])
        out['changed_no_eos']+=int(len(a['words'])==a['stop']==b['stop'] and a['visible']!=b['visible'])
        out['early_either']+=int(min(a['stop'],b['stop'])<len(a['words']))
    assert out['visible']==out['rendered']
    return dict(out)


def audit(tag,partial):
    start,N,L=SPECS[tag]
    file=Path('../data/dllocal/dl-'+tag+'.json.gz')
    data=json.load(gzip.open(file));runs=data['runs'];B=8;G=N//B
    assert (data['tag'],data['start'],data['n'],data['limit'],data['group'])==(tag,start,N,L,B)
    assert data['threads']==1 and data['precise'] and data['model']==CAT[tag]
    if not partial:assert data['complete'] and len(runs)==G
    graph=json.loads(Path('review_batch_'+tag+'.json').read_text())
    assert data['aligned']==graph['hash']
    assert graph['fixed']['prefill']['cross_logit_edges']==graph['fixed']['prefill']['cross_kv_edges']==0
    assert graph['decode_histories']==list(range(32,31+L))
    items,tok,eos,V,duplicate=sample(tag)
    docpos={key:i for i,(key,_) in enumerate(items)}
    assert len(docpos)==N
    actual={k:{} for k in GROUPS};teams={k:{} for k in GROUPS}
    durations={k:[] for k in GROUPS}
    schedule=[]
    for col,row in enumerate(runs):
        order=list(GROUPS)
        random.Random(117000+col).shuffle(order)
        assert row['plan']==order and row['index']==col and set(row['arms'])==set(GROUPS)
        schedule.append(tuple(order))
        for mode,arm in row['arms'].items():
            times=arm['times'];durations[mode].append(times)
            assert len(times)==L and all(math.isfinite(x) and x>0 for x in times)
            if mode=='serial':
                s=arm['individual']
                assert len(s)==B and all(len(v)==L and min(v)>0 for v in s)
                assert [sum(t) for t in zip(*s)]==times
            assert len(arm['docs'])==B
            cohort=[docpos[t['document']] for t in arm['docs']]
            assert len(set(cohort))==B
            for b,u in enumerate(arm['docs']):
                index=docpos[u['document']]
                g,slot=divmod(index,B)
                want=(g-slot)%G if mode.endswith('2') else g
                assert want==col and b==slot and index not in actual[mode]
                actual[mode][index]=decoded(u,items[index][1],tok,eos,V,L)
                teams[mode][index]=set(cohort)-{index}
                assert len(teams[mode][index])==B-1
    assert teams['base']==teams['fixed']==teams['serial'] and teams['base2']==teams['fixed2']
    matched=sorted(set(actual['base'])&set(actual['base2']))
    assert all(not(teams['base'][i]&teams['base2'][i]) for i in matched)
    assert all(actual['base'][i]['ids_digest']==actual['base2'][i]['ids_digest'] for i in matched)
    if not partial:assert len(matched)==N
    pairs={k+'-'+j:compare(actual[k],actual[j]) for k,j in
           [('base','serial'),('base2','serial'),('fixed','serial'),('fixed2','serial'),('base2','base'),('fixed2','fixed')]}
    # At equal incoming histories this contrast only changes the other
    # seven clients. Keep the 8 slots and original groups visible as blocks.
    counts=Counter(i%B for i in matched if actual['base'][i]['visible']!=actual['base2'][i]['visible'])
    counts2=Counter(i//B for i in matched if actual['base'][i]['visible']!=actual['base2'][i]['visible'])
    by_slot=[counts[z] for z in range(B)];by_group=[counts2[z] for z in range(G)]
    if not partial:assert sum(by_slot)==sum(by_group)==pairs['base2-base']['visible']
    vocab=set(tok.get_vocab().values())
    specials=set(tok.get_added_tokens_decoder())
    uncoded={k:sum(t not in vocab for u in w.values() for t in u['words']) for k,w in actual.items()}
    service={k:sum(t in specials for u in w.values() for t in u['words']) for k,w in actual.items()}
    examples=None
    for i in matched:
        x,y=[actual[k][i] for k in ('base','base2')]
        if x['clean_only']==y['clean_only'] or min(x['stop'],y['stop'])<L:continue
        j=next(k for k in range(L) if x['words'][k]!=y['words'][k])
        examples=dict(group_index=i//B,slot=i%B,new_group_index=(i//B-i%B)%G,first_changed=j+1,
                      different_after_nfkc=True,same_prefix_digest=x['ids_digest']==y['ids_digest'],
                      earlier_generated_ids_equal=j,
                      bytes=[len(v['rendered'].encode()) for v in (x,y)],
                      chars=[v['chars'] for v in (x,y)],visible_prefixes=[v['visible'][:16] for v in (x,y)],
                      full_prefixes=[sha(v['full_visible'].encode())[:16] for v in (x,y)])
        break
    speeds={}
    if not partial or data['complete']:
        for name,cut in [('all',slice(None)),('prefill',slice(1)),('decode',slice(1,None))]:
            times={k:[sum(t[cut]) for t in v] for k,v in durations.items()}
            speeds[name]={k:timing(times['serial'],times[k]) for k in ('base','fixed')}
            speeds[name]['base_vs_fixed']=timing(times['base'],times['fixed'])
            speeds[name]['independent_sums']={k:sum(v) for k,v in times.items()}
        for k in ('base','fixed'):
            first=[sum(v) for v in durations['serial']]
            second=[sum(v) for v in durations[k]]
            speeds[k+'_by_order']={}
            for early in [False,True]:
                use=[j for j,order in enumerate(schedule) if (order.index(k)<order.index('serial'))==early]
                if use:speeds[k+'_by_order'][str(early)]=dict(n=len(use),ratio=sum(first[j] for j in use)/sum(second[j] for j in use))
    out=dict(tag=tag,n=N,complete=data['complete'],groups=len(runs),origin=data['start'],old_duplicate_prefixes=duplicate,
             positions_per_request=L,number_paired=len(matched),pairs=pairs,example=examples,speeds=speeds,
             changed_by_group=by_group,changed_by_slot=by_slot,uncoded=uncoded,generated_special=service,
             cpu=data['cpu']['model'],rt=data['version'],distinct_plans=len(set(schedule)))
    out['fixed_matches_serial']=all(not pairs[side].get(k,0) for side in ('fixed-serial','fixed2-serial') for k in ('visible','words','logits_steps','kv_steps'))
    if not partial:
        changed={i for i in matched if actual['base'][i]['visible']!=actual['base2'][i]['visible']}
        def after_removing(u,v):
            use={i for i in matched if i//B!=u and (i//B-i%B)%G!=v}
            return len(changed&use),len(use)
        remaining=[after_removing(u,v) for u in range(G) for v in range(G)]
        out['remove_one_from_each']={
            'min_fraction':min(remaining,key=lambda t:t[0]/t[1]),'max_fraction':max(remaining,key=lambda t:t[0]/t[1]),
            'checked':len(remaining)}
        out['same_group_slot_0']={}
        for earlier in (True,False):
            use={i for i,plan in enumerate(schedule) if (plan.index('base')<plan.index('base2'))==earlier}
            out['same_group_slot_0'][str(earlier)]=[sum((B*i in changed) for i in use),len(use)]
        # Separate changes in the first ID from effects later in the rollout.
        out['first_visible_only']=sum(i in changed and actual['base'][i]['words'][0]!=actual['base2'][i]['words'][0] for i in matched)
        out['changed_by_shifted_group']=[sum((i//B-i%B)%G==j for i in changed) for j in range(G)]
        # Compare actual rendered text, also conditioning on the prefix.
        out['changed_masks_consistent']=all((i in changed)==(actual['base'][i][k]!=actual['base2'][i][k])
                                            for i in matched for k in ('words','clean','clean_only','full_visible','natural'))
    print(tag,len(runs),len(matched),pairs['base2-base'],examples,flush=True)
    if speeds:print(tag,speeds['all'],flush=True)
    return out,set(docpos)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    partial='--partial' in sys.argv
    out={};ids={}
    for tag in [v for v in sys.argv[1:] if v in SPECS] or list(SPECS):
        out[tag],ids[tag]=audit(tag,partial)
        if not partial:
            Path('review_batch_result_'+tag+'.json').write_text(json.dumps(out[tag],indent=2,sort_keys=True,allow_nan=False)+'\n')
    if len(ids)==2:
        both=len(ids['qwen']&ids['smol'])
        print('document overlap',both)
        if not partial:
            Path('review_batch_overlap.json').write_text(json.dumps(dict(smol=len(ids['smol']),qwen=len(ids['qwen']),intersection=both),sort_keys=True)+'\n')
