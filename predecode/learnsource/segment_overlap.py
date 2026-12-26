"""Conservative exact token-overlap audit, independent of all model scores."""
from segment_data import *

def prior_data():
    rows={}
    known=[]
    for part in ('train','test','many','dev','guard','guard_dev','freshguard'):
        d=load(part)
        for k,x in enumerate(d['x']):
            n=d['len'][k]
            known.append(x[:n].tolist()+[int(d['label'][k])])
            if 'alias' in d and not np.array_equal(x,d['alias'][k]):
                known.append(d['alias'][k,:n].tolist()+[int(d['alt'][k])])
    rows['stories']=known
    for part in ('develop','books','wikipedia'):
        f=CACHE/f'phrase-{part}.json'
        rows['phrase-'+part]=[r['x']+r['y'] for r in json.loads(f.read_text())]
    d=load('wikipedia')
    rows['squad-control']=np.column_stack((d['x'],d['label'])).tolist()
    # Optional earlier human calibration. All target IDs are known from the independent index.
    use=HERE/'trie'/'cases.csv'
    if use.exists():
        with use.open() as f:ids={int(r['validation_id']) for r in csv.DictReader(f)}
        values=[]
        for i,r in enumerate(parquet(CBT+'NE/validation-00000-of-00001.parquet','NE-validation.parquet')):
            if i not in ids:continue
            left=(' '.join(r['sentences'])+' '+r['question'].split('XXXXX')[0]).rstrip()
            prefix=TOK.encode(left,add_special_tokens=False).ids[-T:]
            values.append(prefix+TOK.encode(' '+r['answer'],add_special_tokens=False).ids)
        assert len(values)==len(ids)
        rows['trie']=values
    return rows

def ngrams(x,k):
    b=np.asarray(x,dtype='<u2').tobytes()
    for i in range(0,len(b)-2*k+1,2):yield b[i:i+2*k]

def report():
    prior=prior_data()
    sets={part:load('segment-'+part)['tokens'] for part in ('train','dev','books','wiki','stories')}
    major={'books':('phrase-books',),'wiki':('phrase-wikipedia','squad-control'),'stories':('stories',),
           'dev':('phrase-develop','trie'),'train':('phrase-develop','trie')}
    entries={}
    summaries=[]
    for k in (8,24,48):
        train={item for row in sets['train'] for item in ngrams(row,k)}
        all_old={item for values in prior.values() for row in values for item in ngrams(row,k)}
        for part,windows in sets.items():
            local={item for source in major[part] for row in prior.get(source,[]) for item in ngrams(row,k)}
            for source,source_set in [('old',all_old),('same',local),('train',train)]:
                if part=='train' and source=='train':continue
                count=np.asarray([sum(g in source_set for g in ngrams(row,k)) for row in windows],dtype=np.int16)
                entries[f'{part}_{source}_{k}']=count
                summaries.append(dict(part=part,k=k,source=source,n=len(count),windows_overlap=int((count>0).sum()),
                    share=float((count>0).mean()),coverage=float(count.mean()/(T+2-k))))
            del local
        del train,all_old
    np.savez_compressed(SEG/'overlap.npz',**entries)
    with (SEG/'overlap.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0].keys());writer.writeheader();writer.writerows(summaries)
    for r in summaries:
        if r['source']=='old' and r['k']==24:print(r,flush=True)
if __name__=='__main__':report()
