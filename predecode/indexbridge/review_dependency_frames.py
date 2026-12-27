"""Cross-check the archived numerical antecedents of the graph proof.

No text, model, tokenizer, solver, external libraries or generation. This program
consumes the review_dependency_TAG.json reports and the original experiment logs.
The static and the empirical parts must be verified separately.
"""
from pathlib import Path
from statistics import median
import hashlib
import gzip,json,sys,math

DATA=Path('../data')
CAT=json.loads(Path('../intsafe/decoder_files.json').read_text())
SIG=dict(medium='67f94f641a039533e846f1c429d21be46a9601bc458109db1d1a5e7e5f310c9f',
         qwen='075bffe8ffbc55d68620fa65a4d2aad43d65d68a41622f4953c13437ef07c0e9',
         smol='425c0094f7be775e8ef7a372eefa259b0b117b25ab74b2d9894390c45b4880ee')


def digest(h):
    return isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef')


def log(path,tag,window,partial):
    G=json.loads(Path('review_dependency_'+tag+'.json').read_text())
    checks=G['checks']['aligned']
    assert checks['graph_hash']==SIG[tag] and G['width']==window
    assert checks['logit_mask']==[(1<<(k+1))-1 for k in range(window)]
    assert checks['possible_kv_edges']==checks['possible_logit_edges']==0
    assert checks['kv_rows']==checks['unchanged_old_prefix']*window
    assert not checks['kv_rows_with_future'] and not checks['logit_rows_with_future']
    a,b,c=G['lengths'];assert c==b-a+1
    d=json.loads(gzip.decompress((DATA/path).read_bytes()))
    assert d['model']==CAT[tag] and d['tag']==tag
    assert d['version']==G['inference_version'] and d['threads']==G['inference_threads']
    assert d.get('flag',d.get('precise'))
    if not partial:assert d['complete'] and len(d['runs'])==d['count']
    assert 0<len(d['runs'])<=d['count']
    if tag=='medium':
        assert d['proposal']==CAT['smol'] and d['aligned']==SIG[tag]
        assert d['attention']['graph_nodes']==checks['nodes'] and d['transform']['window']==window
    else:
        assert d['setup']['g_hash']==SIG[tag] and d['setup']['window']==window
        assert d['setup']['graph_nodes']==checks['nodes']
    return d,G['vocab'],range(a,b+1)


def vocabularies():
    from pathlib import Path
    result={}
    for tag in ('medium','qwen','smol'):
        raw=Path('../cache/cq',tag+'-tokenizer.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==CAT[tag]['files']['tokenizer.json'][2]
        tk=json.loads(raw)
        ordinary=set(tk['model']['vocab'].values())
        added={a['id'] for a in tk['added_tokens']}
        ids=ordinary|added
        assert min(ids)==0 and len(ids)==max(ids)+1
        result[tag]=dict(n=len(ids),added=len(added),maximum=max(ids))
    assert result['smol']==result['medium'] and result['medium']['n']==49152
    assert result['qwen']['n']==151665
    return result


def probes(partial):
    prior=set()
    out={}
    for source,file,n,start,count in [('DH','dhlocal/dh-medium.json.gz',3,352,96),('DI','dilocal/di-medium.json.gz',8,448,192)]:
        data,V,H=log(file,'medium',2,partial)
        assert data['start']==start and data['count']==count and 32 in H and V==49152
        rows=data['runs'];verified=0;unstable=0;changes=0;anchors=0
        for r in rows:
            assert r['document'] not in prior
            prior.add(r['document'])
            assert V==r['vocab'] and 0<=r['a']<V
            assert len(r['offered'])==len(set(r['offered']))==n
            assert min(r['offered'])>=0 and max(r['offered'])<V
            assert digest(r['digest']) and digest(r['ids_digest']) and digest(r['step']['hash'])
            if source=='DI':
                fixed=r['fixed'];base=r['hashes'];num=r['equal']
            else:
                fixed=r['arms']['aligned']['hashes'];base=r['arms']['base']['hashes'];num=r['arms']['aligned']['step_equal']
            assert len(fixed)==len(base)==n and all(digest(x) for x in fixed+base)
            assert num==sum(x==r['step']['hash'] for x in fixed)
            assert num==n
            verified+=num;anchors+=int(num==n and len(set(fixed))==1)
            unstable+=int(len(set(base))>1)
            changes+=sum(x!=r['step']['hash'] for x in base)
        out[source]=dict(rows=len(rows),known_hashes=verified,possible_ids_per_row=V,conditional_complete=anchors,
                         conditional_pairs=anchors*V,additional_pairs=anchors*(V-n),
                         base_rows_with_disagreement=unstable,base_different_hashes=changes)
    return out


def dc():
    data,V,H=log('dbverify/dc-qwen.json.gz','qwen',8,False)
    rows=data['runs']
    assert data['start']==224 and data['count']==len(rows)==96 and 32 in H
    assert len({r['document'] for r in rows})==96
    total=0;cache_total=0
    for r in rows:
        a=r['arms']['aligned']
        assert digest(r['digest']) and digest(r['kv']) and a['kv']==r['kv']
        assert a['logit_count']==8*V and a['kv_count']==40*48*2*64
        assert a['cross_kv_count']==33*48*2*64
        assert a['logit_changed']==a['kv_changed']==a['cross_kv_changed']==a['cross_logit_changed']==0
        assert len(r['serial'])==len(a['oracle'])==8
        for x,y in zip(r['serial'],a['oracle']):
            assert digest(y['hash']) and all(y[k]==v for k,v in x.items())
        assert a['alternative']['hash']==a['oracle'][0]['hash']
        total+=a['logit_count']
        cache_total+=a['kv_count']*8//40
    return dict(rows=len(rows),vocab=V,threads=data['threads'],logit_cells=total,new_cache_cells=cache_total,
                logit_changed=0,cache_changed=0,possible_matrix_index_tails_per_row=str(V**7),possible_tokenizer_id_tails_per_row=str(151665**7))


def dd():
    data,V,H=log('ddlocal/dd-smol.json.gz','smol',2,False)
    rows=data['runs'];eligible=0
    assert data['start']==0 and data['count']==len(rows)==384
    assert len({r['document'] for r in rows})==384
    for r in rows:
        a=r['arms']['aligned']
        assert r['length']-1 in H and digest(r['kv']) and digest(r['serial']['hash'])
        assert a['same_kv'] and len(a['trials'])==2
        assert {t['guess'] for t in a['trials']}==set(data['tokens'][2:])
        for t in a['trials']:
            assert t['pred']==r['serial'] and t['kv']==r['kv'] and t['cells']==0
            assert ('post' in t)==(t['pred']['token']==data['tokens'][1])
            if 'post' in t:assert t['post']==r['answer']
        assert a['eligible']==(r['serial']['token']==data['tokens'][1])
        eligible+=a['eligible']
    return dict(rows=len(rows),known_trials=len(rows)*2,vocab=V,lengths=len({r['length']-1 for r in rows}),
                matching_first_logit_and_kv=len(rows),common_forced_post=eligible,
                conditional_first_pairs=len(rows)*V,conditional_rejected_pairs=len(rows)*(V-1))


def unpack(r,seq,V,H,n):
    u=r['arms'][seq];a=r['first'];i=0
    ids=[];hashes=[];states=[];reject=accept=terminal=0
    for t in u['steps']:
        assert 0<=a<V and t['at']==i and t['start']==a and i<n
        assert r['length']+i in H
        L=len(t['ids'])
        assert L==1+int(t['keep']) and 1<=L<=2
        assert L==len(t['logits'])==len(t['kv'])
        assert all(digest(x) for x in t['logits']+t['kv'])
        if seq=='serial':assert t['b'] is None and not t['keep']
        else:
            assert 0<=t['b']<V and digest(t['guess'])
            assert t['keep']==(t['b']==t['ids'][0] and i+1<n)
            if t['keep']:accept+=1
            elif i+1==n:terminal+=1
            else:reject+=1
        ids.extend(t['ids']);hashes.extend(t['logits']);states.extend(t['kv'])
        i+=L;a=ids[-1]
    assert i==n and ids==u['ids'] and max(ids)<V and min(ids)>=0
    return (ids,hashes,states),(accept,reject,terminal)


def dj(partial):
    files=sorted(DATA.glob('djlocal/dj-*.json.gz'))
    assert files
    seen=set();prompts=set();calls=kept=refused=end=saved=rows=0
    optional=[]
    for f in files:
        d,V,H=log(f.relative_to(DATA),'medium',2,partial);n=d['limit']
        assert n==16
        for r in d['runs']:
            index=(r['domain'],r['order']);s=r['prompt_sha']
            assert 24<=index[1]<=47 and digest(s) and index not in seen and s not in prompts
            seen.add(index);prompts.add(s)
            serial,_=unpack(r,'serial',V,H,n)
            fixed,counts=unpack(r,'aligned',V,H,n)
            assert fixed==serial
            assert r['arms']['serial']['text']==r['arms']['aligned']['text']
            u,v,w=counts
            assert 2*u+v+w==n and w<=1
            lengths=len(r['arms']['aligned']['steps'])
            assert lengths==u+v+w
            calls+=lengths;kept+=u;refused+=v;end+=w;saved+=n;rows+=1
            optional.append(v*math.log10(V-1)+w*math.log10(V))
    if not partial:assert len(seen)==rows==96 and len({k[0] for k in seen})==4
    return dict(rows=rows,kept=kept,nonterminal_rejections=refused,final_single=end,calls=calls,
                fixed_pairs=calls*V,saved_positions=saved,vocab=V,
                same_schedule_log10=dict(min=min(optional),median=median(optional),max=max(optional)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    partial='--partial' in sys.argv
    out=dict(vocabularies=vocabularies(),DC=dc(),DD=dd(),**probes(partial),DJ=dj(partial))
    print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))
    if not partial:Path('review_dependency_frames.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
