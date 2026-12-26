"""Reversible prefix-only renaming on a fixed raw window; evaluate original human words."""
from books import *

def symbols(mode):
    if mode=='rare':return [TOK.decode([int(v)]).strip() for v in POOL['test']]
    d=load('train',128)
    counts=np.bincount(d['x'][d['mask']],minlength=V)
    return [TOK.decode([int(v)]).strip() for v in sorted(POOL['train'],key=lambda x:(-counts[x],x))]

def permute(text,kind,pool,doc):
    # The answer is deliberately absent from the function signature.
    occupied=set(m.group() for m in CAP.finditer(text))
    supply=[w for w in pool if w not in occupied]
    order=[]
    for m in reversed(list(CAP.finditer(text))):
        word=m.group()
        if word in STOP or word in order or m.start()==0 or text[m.start()-1]!=' ':continue
        order.append(word)
    rng=np.random.default_rng(5507+doc)
    if kind in ('rare','common_random'):
        supply=list(rng.permutation(supply[:16]))
    table={}
    for word,slot in zip(order[:16],supply):
        table[word]=str(slot)
        table[str(slot)]=word
    assert all(table[v]==k for k,v in table.items())
    changed=CAP.sub(lambda m:table.get(m.group(),m.group()),text)
    assert CAP.sub(lambda m:table.get(m.group(),m.group()),changed)==text
    return changed,table

def build_modes(modes=('rare','common','common_random')):
    original=[r for r in json.loads((CACHE/'cbt_cases.json').read_text()) if r['kind']=='original']
    meta={}
    for mode in modes:
        pool=symbols(mode)
        records=[]
        no_change=0
        lines=['doc,book,location,visible_tokens,model_tokens,dictionary_size,answer_recoded,encoded_sha']
        for r in original:
            x,y=r['x'],r['y']
            text=TOK.decode(x)
            changed,table=permute(text,mode,pool,r['doc'])
            after=TOK.encode(changed,add_special_tokens=False).ids
            # Re-encoding a prefix cut through a BPE sequence need not preserve its first token.
            if len(after)>len(x) or TOK.decode(after)!=changed or not table:
                after=x
                table={}
                no_change+=1
            # Only now read the target to verify the generated continuation, never to select a mapping.
            word=TOK.decode(y)[1:]
            match=table.get(word,word)
            gold=TOK.encode(' '+match,add_special_tokens=False).ids
            assert table.get(match,match)==word
            item={**r,'kind':mode,'x':after,'y':gold,'recoded':int(match!=word),'slots':len(table)//2}
            records.append(item)
            lines.append(','.join(map(str,[r['doc'],r['book'],r['location'],len(x),len(after),
                                     len(table)//2,item['recoded'],rowhash(after+gold)])))
        write_json(CACHE/f'cbt-{mode}.json',records)
        filename=Path(f'cbt-map-{mode}.csv')
        filename.write_text('\n'.join(lines)+'\n')
        meta[mode]=dict(n=len(records),no_change=no_change,encoded_answer=sum(r['recoded'] for r in records),
                        pool=pool,sha=sha(filename),cache_sha=sha(CACHE/f'cbt-{mode}.json'))
    write_json('cbt-transform.json',meta)
    print(meta)
if __name__=='__main__':build_modes()
