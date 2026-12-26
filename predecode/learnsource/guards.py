"""Move both guard sets beyond the exact AD boundary and all adaptation stories."""
from prepare import *
def refresh():
    meta=json.loads(Path('corpus.json').read_text())
    assert 'guards_start' not in meta
    name=Path('cases.tsv')
    lines=[line for line in name.read_text().splitlines() if not line.startswith('guard')]
    used={line.split('\t')[-1] for line in lines[1:]}
    seen={mark(doc) for doc in documents('val')}
    gen=enumerate(documents('train'))
    for part in ('guard_dev','guard'):
        d=load(part)
        count=0
        for doc,story in gen:
            tag=mark(story)
            if tag in seen:continue
            seen.add(tag)
            if doc<=meta['last_doc']:continue
            x=TOK.encode(story,add_special_tokens=False).ids
            if len(x)<=T or 1 in x or rowhash(x[:T]) in used:continue
            used.add(rowhash(x[:T]))
            d['x'][count]=d['alias'][count]=x[:T]
            d['label'][count]=d['alt'][count]=x[T]
            d['doc'][count]=doc
            lines.append('\t'.join(map(str,[part,doc,0,T,-1,'',x[T],rowhash(x[:T])])))
            count+=1
            if count==len(d['x']):break
        assert count==len(d['x'])
        np.savez_compressed(CACHE/(part+'.npz'),**d)
        meta['splits'][part].update(sha=sha(CACHE/(part+'.npz')),mean_gap=None)
    meta['guards_start']=meta['last_doc']+1
    meta['last_doc']=doc
    name.write_text('\n'.join(lines)+'\n')
    meta['cases_sha']=sha(name)
    write_json('corpus.json',meta)
    print('independent guard sets',meta['guards_start'],doc)
if __name__=='__main__':refresh()
