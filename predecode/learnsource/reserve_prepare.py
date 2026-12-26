"""Fresh natural-text risk controls, kept separate from all earlier tuning examples."""
from prepare import *
from reserve_data import cases
from external import SQUAD,parquet
from collections import Counter

def guard_stories():
    threshold=json.loads(Path('corpus.json').read_text())['last_doc']
    seen={mark(doc) for doc in documents('val')}
    for no,doc in enumerate(documents('train')):
        tag=mark(doc)
        if tag in seen:continue
        seen.add(tag)
        if no>threshold:yield no,doc,None

def passages():
    path=SQUAD+'plain_text/validation-00000-of-00001.parquet'
    seen=set()
    for no,row in enumerate(parquet(path,'squad-validation.parquet')):
        s=row['context']
        if mark(s) in seen:continue
        seen.add(mark(s))
        yield no,s,row['title']

def make_group(name,gen,size,used):
    data=[]
    for doc,text,group in gen:
        x=TOK.encode(text,add_special_tokens=False).ids
        if len(x)<=T or 1 in x[:T+1] or rowhash(x[:T]) in used:continue
        used.add(rowhash(x[:T]))
        data.append((doc,x[:T],x[T],group))
        if len(data)==size:break
    assert len(data)==size
    groups=sorted(set(r[-1] for r in data))
    out=dict(doc=np.asarray([r[0] for r in data]),x=np.asarray([r[1] for r in data],np.int16),
        label=np.asarray([r[2] for r in data],np.int16),topic=np.asarray([groups.index(r[3]) for r in data]),
        len=np.full(size,T,np.int16))
    np.savez_compressed(CACHE/(name+'.npz'),**out)
    return out,groups

def build():
    index=[s.split('\t') for s in Path('cases.tsv').read_text().splitlines()[1:]]
    used={row[-1] for row in index}
    old={int(row[1]) for row in index}
    known={int(v) for v in load('train',1280)['doc']}
    rows=[];meta={}
    for part in ('fresh-clean','fresh-alias','freshguard','wikipedia'):
        if part in ('fresh-clean','fresh-alias'):
            data=cases(part,21713)
            assert not set(map(int,data['doc']))&known
            groups=[]
        elif part=='freshguard':
            data,groups=make_group(part,guard_stories(),512,used)
            assert not set(map(int,data['doc']))&old
        else:
            data,groups=make_group(part,passages(),1024,used)
        meta[part]=dict(n=len(data['doc']),groups=groups,
           source_sha=sha(CACHE/'squad-validation.parquet') if part=='wikipedia' else sha(DATA/'train.parquet'))
        for i,v in enumerate(data['doc']):
            n=int(data['len'][i])
            x=list(data['x'][i,:n])+[int(data['label'][i])]
            rows.append((part,int(v),int(data['topic'][i]) if 'topic' in data else -1,n,rowhash(x)))
    p=Path('reserve/fresh.csv')
    p.write_text('part,doc,topic,length,sha256\n'+''.join(','.join(map(str,row))+'\n' for row in rows))
    meta['sha']=sha(p)
    write_json('reserve/fresh.json',meta)
    print('independent source windows',Counter(r[0] for r in rows),meta['sha'])
if __name__=='__main__':build()
