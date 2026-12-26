"""Independently verify the AD overlap boundary, split membership and causal name masks."""
from prepare import *
import collections
def check():
    meta=json.loads(Path('corpus.json').read_text())
    assert meta['cases_sha']==sha('cases.tsv')
    splits=meta['splits']
    by_doc={}
    prefix=set()
    rows={}
    for part in splits:
        assert sha(CACHE/(part+'.npz'))==splits[part]['sha']
        d=load(part)
        rows[part]=d
        for j,doc in enumerate(d['doc']):
            assert int(doc) not in by_doc
            by_doc[int(doc)]=(part,j)
            prefix_ids=d['x'][j,:d['len'][j]]
            h=rowhash(prefix_ids)
            assert h not in prefix
            prefix.add(h)
            if part.startswith('guard'):continue
            assert not (set(prefix_ids)&HELD)
            names=visible_names(prefix_ids)
            assert list(np.flatnonzero(d['mask'][j]))==names
            if part!='many':
                assert len(names)==2
                assert d['src'][j]==names[j%2]
            else:assert len(set(prefix_ids[names]))>=3
            # Every source is uniquely determined by the supervised continuation.
            target=d['label'][j]
            places=np.flatnonzero(prefix_ids[names]==target)
            assert len(places)==1 and names[places[0]]==d['src'][j]
            assert d['len'][j]-d['src'][j]>=8
            if part!='train':
                alt=d['alias'][j,:len(prefix_ids)]
                assert np.all(alt[names]!=prefix_ids[names])
                assert np.all((alt!=prefix_ids)==d['mask'][j,:len(prefix_ids)])
                assert alt[d['src'][j]]==d['alt'][j]
                assert set(alt[names]).issubset(POOL['dev' if part=='dev' else 'test'])
    val={mark(doc) for doc in documents('val')}
    used=set()
    observed=set()
    ad=json.loads((AD/'corpus.json').read_text())
    count=0
    boundary=-1
    overlap=[]
    for docno,story in enumerate(documents('train')):
        tag=mark(story)
        if count<ad['train_docs'] and tag not in val:
            count+=1
            boundary=docno
            used.add(tag)
        if docno in by_doc:
            part,j=by_doc[docno]
            d=rows[part]
            assert tag not in observed and tag not in val
            if tag in used:overlap.append([docno,part,j])
            observed.add(tag)
            x=TOK.encode(story,add_special_tokens=False).ids
            start=int(d['start'][j]);length=int(d['len'][j])
            assert x[start:start+length]==d['x'][j,:length].tolist() and x[start+length]==d['label'][j]
        if docno>=max_doc:break
    assert len(observed)==len(by_doc)
    print('AD last raw document',boundary,'overlap with all parts',overlap)
    info={'ad_last_raw':boundary,'overlap':overlap,'unique_stories':len(observed),
          'unique_prefixes':len(prefix),'val_unique':len(val),
          'split_min_doc':{part:int(d['doc'].min()) for part,d in rows.items()}}
    write_json('verified.json',info)
    if overlap:
        assert all(r[1].startswith('guard') for r in overlap)
        raise ValueError('Refresh the unfiltered guard split before using it.')
if __name__=='__main__':
    max_doc=json.loads(Path('corpus.json').read_text())['last_doc']
    check()
