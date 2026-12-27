"""Independent DD/DE audit from archived records. No model execution.

The ARC-Easy public training split is read in memory, by revision and SHA256.
Only aggregate outputs are saved. A local file with matching digest may be
specified as ARC_TRAIN=/path/to/ARC-Easy/train-00000-of-00001.parquet.
"""
from pathlib import Path
from collections import Counter
import json,gzip,math,os,statistics,struct,urllib.request
import numpy as np
from review_ghost import sha,verify_file,docs,select,pair,quantiles,Tokenizer,CATALOG,CACHE,DATA,wilson
from review_frontier import constants,values
from review_vocab import DE
from review_visible import projection

ARC='https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/train-00000-of-00001.parquet'
DIGEST='b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5'
LETTERS='ABCD'


def digest(ids):
    return sha(struct.pack('<'+str(len(ids))+'i',*ids))


def loaded(task,tag):
    b=(DATA/(task+'local')/(task+'-'+tag+'.json.gz')).read_bytes()
    d=json.loads(gzip.decompress(b))
    assert d['model']==CATALOG[tag] and d['tag']==tag and d['flag']
    assert len(d['runs'])<=d['count']
    if d['complete']:assert len(d['runs'])==d['count']
    source=CACHE/(tag+'-tokenizer.json')
    verify_file(source,CATALOG[tag]['files']['tokenizer.json'])
    tok=Tokenizer.from_file(str(source))
    return d,tok


def arc_source(tok,n):
    import pyarrow as pa,pyarrow.parquet as pq
    path=os.environ.get('ARC_TRAIN')
    if path:b=Path(path).read_bytes()
    else:
        with urllib.request.urlopen(ARC,timeout=45) as f:b=f.read()
    assert sha(b)==DIGEST
    rows=pq.ParquetFile(pa.BufferReader(b)).read(use_threads=False).to_pylist()
    chosen=[]
    for i in sorted(range(len(rows)),key=lambda i:sha(f'DD26/{i}'.encode())):
        r=rows[i]
        if r['answerKey'] not in LETTERS or r['choices']['label']!=list(LETTERS) or len(r['choices']['text'])!=4:continue
        prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
        prompt+=r['question']+'\n'
        prompt+='\n'.join(f'{letter}. {text}' for letter,text in zip(LETTERS,r['choices']['text']))
        prompt+='\nChoose the best answer. Reply with the letter A, B, C, or D.<|im_end|>\n<|im_start|>assistant\nThe answer'
        ids=tok.encode(prompt,add_special_tokens=False).ids
        if len(ids)>224:continue
        chosen.append((i,r['answerKey'],sha(prompt.encode()),digest(ids),len(ids),ids[-1]))
        if len(chosen)==n:break
    assert len(chosen)==n and len({v[2] for v in chosen})==n
    return chosen


def dd(tag='smol'):
    log,tok=loaded('dd',tag)
    assert log['start']==0 and log['digest']==DIGEST
    selected=arc_source(tok,log['count'])
    def atom(w):
        ids=tok.encode(' '+w,add_special_tokens=False).ids
        assert len(ids)==1
        return ids[0]
    a,r,b,c=map(atom,('answer','is','was','could'))
    assert [a,r,b,c]==log['tokens'] and len({a,r,b,c})==4
    letters=list(map(atom,LETTERS))
    assert letters==log['letters'] and len(set(letters))==4
    def check(answer):
        x=answer['logits']
        assert len(x)==4 and answer['letter']==LETTERS[x.index(max(x))]
        assert sorted(x)[-1]-sorted(x)[-2]==answer['gap']
        if answer['raw']['token'] in letters:
            assert letters.index(answer['raw']['token'])==x.index(max(x))
    static,W,vs,bias=constants(tag,np.asarray([[a,b,c]]))
    v,factor,change=values(static['exact'],W,vs,bias)
    rows=log['runs'];arms={'base':{},'aligned':{}}
    for seq,row in enumerate(rows):
        i=row['document']
        assert (i,row['gold'],row['prompt'],row['ids_digest'],row['length'],a)==selected[seq]
        check(row['answer'])
        for key in arms:
            e=row['arms'][key]
            t,u=e['trials']
            assert [t['guess'],u['guess']]==[b,c]
            assert e['same_kv']==(t['kv']==u['kv'])
            for alt in (t,u):
                assert bool(alt['cells'])==(alt['kv']!=row['kv'])
                assert ('post' in alt)==(alt['pred']['token']==r)
                if 'post' in alt:check(alt['post'])
            ok=t['pred']['token']==u['pred']['token']==row['serial']['token']==r
            assert e['eligible']==ok
            stats=dict(eligible=ok,cache=not e['same_kv'],both_clean=t['kv']==u['kv']==row['kv'],
                       serial_r=row['serial']['token']==r,
                       answer_clean=row['answer']['letter']==row['gold'])
            arms[key][i]=stats
            if not ok:continue
            post1,post2=t['post'],u['post']
            x,y=post1['letter'],post2['letter'];z=row['answer']['letter'];gold=row['gold']
            exact=post1['raw']['token']!=post2['raw']['token']
            switched=x!=y
            both=all(p['raw']['token'] in letters for p in (post1,post2))
            assert switched==e['diff'] and exact==e['raw']
            if switched or exact:
                assert not e['same_kv']
                assert e['checks']==[[p['raw']['hash'],row['answer']['raw']['hash']] for p in (post2,post1)]
            if e['same_kv']:assert post1==post2
            gap=min(post1['gap'],post2['gap'])
            stats.update(switch=switched,raw=exact,both=both,raw_both=exact and both,
                    correctness=(x==gold)!=(y==gold),was_correct=x==gold,could_correct=y==gold,
                    was_diff=x!=z,could_diff=y!=z,any_diff=x!=z or y!=z,both_diff=x!=z and y!=z,
                    both_exact=post1==post2==row['answer'],direction=x+y,min_margin=gap,
                    corrected_was=x==gold and y!=gold,corrected_could=x!=gold and y==gold,
                    repair_checks=switched or exact,
                    decision_gap=min(t['pred']['gap'],u['pred']['gap'],row['serial']['gap']))
    def summary(data):
        z=list(data.values());ok=[x for x in z if x['eligible']]
        def cnt(key,rows):return sum(r[key] for r in rows)
        initial={k:cnt(k,z) for k in ('eligible','cache','both_clean','serial_r','answer_clean')}
        conditional={k:cnt(k,ok) for k in ('switch','raw','both','raw_both','correctness','was_correct','could_correct','answer_clean','was_diff','could_diff','any_diff','both_diff','both_exact','corrected_was','corrected_could','repair_checks')}
        return dict(n=len(z),all=initial,eligible=conditional,
            switch_total=wilson(conditional['switch'],len(z)),switch_interval=wilson(conditional['switch'],len(ok)),
            direction=dict(sorted(Counter(v['direction'] for v in ok if v['switch']).items())),
            switch_gap=quantiles(v['min_margin'] for v in ok if v['switch']),
            correction_gap=quantiles(v['decision_gap'] for v in ok if v['switch']),
            robust={str(t):sum(v['switch'] and v['min_margin']>t for v in ok) for t in (0,.001,.01,.1)})
    x,y=arms.values();common=[i for i in x if x[i]['eligible'] and y[i]['eligible']]
    before={i:x[i] for i in common};after={i:y[i] for i in common}
    return dict(complete=log['complete'],planned=log['count'],n=len(rows),
                static_prediction=dict(changed_v=int(v[0]),total_v=W.shape[1],scale_ratio=float(factor[0]),different_calibration=bool(change[0])),
                arms={k:summary(v) for k,v in arms.items()},
                common={k:pair(before,after,k) for k in ('switch','raw','correctness','any_diff','cache','both_clean')},
                common_accuracy={k:summary(u)['eligible'] for k,u in (('base',before),('aligned',after))})


def metrics(values):
    z=Counter(values);n=len(values)
    if not n:return None
    h=-sum(v/n*math.log2(v/n) for v in z.values())
    loss=1-max(z.values())/n
    return dict(classes=len(z),entropy=h,error=loss,capacity=math.log2(len(z)))


def de(tag='smol'):
    d,tok=loaded('de',tag)
    assert d['start']==320 and d['count']==32
    ordered=docs();source=dict(ordered)
    spec,_,_=select(tag,ordered,limit=352)
    assert len(spec)==352
    assert not {x[2] for x in spec[:320]}&{x[2] for x in spec[320:]}
    eos=set(d['eos'])
    offers=[]
    for w in DE:
        ids=tok.encode(' '+w,add_special_tokens=False).ids
        if len(ids)==1:offers.append(ids[0])
    assert offers[:32]==d['candidates'] and len(set(offers[:32]))==32
    rows=[]
    def visible(seq):
        end=next((i for i,v in enumerate(seq) if v in eos),len(seq))
        return tok.decode(seq[:end],skip_special_tokens=True)
    for index,row in enumerate(d['runs']):
        i=row['document']
        assert (i,row['ids_digest'])==tuple(spec[320+index][:2])
        assert row['serial']['token']==row['r']
        ids=tok.encode(source[i],add_special_tokens=False).ids
        head=ids[:32];post=[row['a'],row['r']]
        assert len(row['offers'])==32
        assert [x['b'] for x in row['offers']]==offers[:32]
        good=[]
        for x in row['offers']:
            ok=x['b']!=row['r']==x['pred']['token']
            assert x['eligible']==ok==('next' in x)
            if not ok:continue
            assert len(x['next'])==8
            y=[v['token'] for v in x['next']]
            assert all(sha(tok.decode(y[:k+1],skip_special_tokens=False).encode())==x['raw'][k] for k in range(8))
            assert all(sha(visible(y[:k+1]).encode())==x['visible'][k] for k in range(8))
            good.append(x)
        expected=[]
        seen=set()
        for x in good:
            if x['visible'][-1] not in seen:
                expected.append(x);seen.add(x['visible'][-1])
            if len(expected)==3:break
        expected.extend([x for x in good if x not in expected][:3-len(expected)])
        assert len(row['checks'])==len(expected)
        for rep,chosen in zip(row['checks'],reversed(expected)):
            assert rep['b']==chosen['b'] and rep['kv']==chosen['kv']
            assert rep['outputs']==[x['hash'] for x in chosen['next']]
            assert rep['repaired']==[x['hash'] for x in row['ref']]
        rec=dict(n=len(good),repeats=len(expected),early_eos=bool(set(post)&eos),
                 new_kv=len({x['kv'] for x in good}),post_is_eos=post[-1] in eos)
        if not good:rows.append(rec);continue
        for t in (1,2,4,8):
            ids3=[tuple(s['token'] for s in x['next'][:t]) for x in good]
            clipped=[]
            for seq in ids3:
                given=post+list(seq)
                end=next((i for i,k in enumerate(given) if k in eos),len(given))
                clipped.append(tok.decode(head+given[:end],skip_special_tokens=True))
            rec[str(t)]={k:metrics(vals) for k,vals in (('ids',ids3),('visible',[x['visible'][t-1] for x in good]),
                    ('full',clipped),('letters',[projection(s) for s in clipped]))}
        rows.append(rec)
    def aggregate(z):
        out={}
        if not z:return None
        for t in ('1','2','4','8'):
            out[t]={}
            for kind in ('ids','visible','full','letters'):
                zz=[x[t][kind] for x in z]
                out[t][kind]=dict(n=len(zz),counts=quantiles(x['classes'] for x in zz),
                        mean={k:statistics.mean(x[k] for x in zz) for k in ('classes','entropy','capacity','error')},
                        at_least_4=sum(x['classes']>=4 for x in zz),at_least_8=sum(x['classes']>=8 for x in zz),
                        histogram=dict(sorted(Counter(x['classes'] for x in zz).items())))
        return out
    return dict(complete=d['complete'],n=len(rows),planned=d['count'],early_eos=sum(x['early_eos'] for x in rows),
                post_is_eos=sum(x['post_is_eos'] for x in rows),eligible_histogram=dict(sorted(Counter(x['n'] for x in rows).items())),
                checks=sum(x['repeats'] for x in rows),at_least_16=sum(x['n']>=16 for x in rows),
                total_eligible=sum(x['n'] for x in rows),distinct_kv=quantiles(x['new_kv'] for x in rows),
                all_with_support=aggregate([x for x in rows if x['n']]),threshold=aggregate([x for x in rows if x['n']>=16]))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    for protocol,fn in (('de',de),('dd',dd)):
        out=fn()
        print(protocol,out['n'],out['planned'],out['complete'],flush=True)
        Path('review_'+protocol+'.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
