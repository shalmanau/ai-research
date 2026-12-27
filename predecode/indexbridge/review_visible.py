"""Check whether differing next-token IDs also differ in displayed text.

No model calls. No individual tokens or source text are written.
This is a coarse typography control, not a semantic judgement.
"""
import json,gzip,struct,unicodedata as ud
from pathlib import Path
from collections import defaultdict,Counter
from review_ghost import docs,select,CACHE,DATA,sha,collect,Tokenizer


def projection(t):
    return ''.join(z for z in ud.normalize('NFKC',t).casefold() if z.isalnum())


def event(tok,ban,prefix,choices):
    assert len(set(choices))>=2
    strings=[tok.decode(prefix+[t],skip_special_tokens=True) for t in dict.fromkeys(choices)]
    special=bool(set(prefix+choices)&ban)
    replacement=any('\ufffd' in s for s in strings)
    visible=len(set(strings))>1
    alpha=len(set(map(projection,strings)))>1
    assert not alpha or visible
    return dict(n=1,special=int(special),replacement=int(replacement),visible=int(visible),
                alphabetic_or_numeric=int(alpha),punctuation_or_case=int(visible and not alpha),
                same_display=int(not visible),clean_alphabetic_or_numeric=int(alpha and not special and not replacement))


def go():
    ordered=docs();source=dict(ordered)
    known={}
    out={}
    for task in ('cz','db','da','dc'):
        for file in sorted((DATA/(task+'local')).glob(task+'-*.json.gz')):
            if 'pilot' in file.name:continue
            log=json.loads(gzip.decompress(file.read_bytes()))
            tag=log['tag']
            if tag not in known:
                tok=Tokenizer.from_file(str(CACHE/(tag+'-tokenizer.json')))
                spec,ban,_=select(tag,ordered,limit=320)
                known[tag]=tok,ban,spec
            tok,ban,spec=known[tag]
            measures=defaultdict(Counter)
            for index,row in enumerate(log['runs']):
                i=row['document']
                ids=tok.encode(source[i],add_special_tokens=False).ids
                selected=spec[index+log['start']]
                assert selected[0]==i
                assert selected[1]==row['ids_digest']==sha(struct.pack('<40i',*ids[:40]))
                prefix=ids[:32]+[row['a']]
                cases=row['arms'] if task!='da' else {'ragged':row['ragged']}
                for key,arm in cases.items():
                    def note(name,prefix,xs):
                        if len(set(xs))>1:measures[key+'_'+name].update(event(tok,ban,prefix,xs))
                    if task=='cz' and 'two' in arm:
                        q,f,fix,cyc=collect(arm['two'])
                        if len(fix)>=2:note('double',prefix,[q[i] for i in fix])
                        for x,y in cyc:note('cycle',prefix,[q[x],q[y]])
                        note('first_suffix_change',prefix,f)
                    if task=='db':
                        if not arm['eligible']:continue
                        assert [arm['trials'][i]['pred']['token'] for i in (0,1)]==[row['r']]*2
                        seq=prefix+[row['r']]
                        for state in arm['steps']:
                            assert seq[-1]==state['word']
                            ids2=[state[q]['token'] for q in ('left','right')]
                            note('changed',seq,ids2)
                            seq=seq+[ids2[0]]
                        continue
                    if task=='cz':
                        if 'eight' not in arm:continue
                        arm=arm['eight']
                    note('block_suffix_change',prefix,[arm['oracle'][0]['token'],arm['alternative']['token']])
                    p=prefix
                    for j,(a,b) in enumerate(zip(arm['oracle'],row['serial'])):
                        x=a['token'];y=b['token']
                        if x!=y:
                            note('reject' if j<7 else 'bonus_only',p,[x,y])
                            break
                        p=p+[x]
            out[file.name]=dict(n=len(log['runs']),complete=log['complete'],events=dict(measures))
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    out=go()
    Path('review_visible.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    for key,v in out.items():print(key,v['n'],[(k,z['n'],z['visible'],z['alphabetic_or_numeric'],z['clean_alphabetic_or_numeric']) for k,z in sorted(v['events'].items())])
