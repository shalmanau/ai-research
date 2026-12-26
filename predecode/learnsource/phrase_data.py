"""Human-text sources and lexical spans for a prefix-only single-word suggestion."""
from common import *
from books import STOP
from external import CBT, SQUAD, parquet
from collections import Counter
import re,csv

PHRASE=HERE/'phrase'
PHRASE.mkdir(exist_ok=True)
TOKEN=[TOK.decode([i]) for i in range(V)]
BOUND=np.asarray([not (v or ' ')[0].isalnum() for v in TOKEN])
TITLE=re.compile(r' [A-Z][a-z]*$')
INITIAL=re.compile(r'[A-Z][a-z]*$')
REST=re.compile(r'[a-z]+$')

def spans(prefix):
    """Only complete, previously visible words with an ASCII uppercase initial."""
    out=[]
    n=len(prefix)
    for i,token in enumerate(prefix):
        s=TOKEN[token]
        j=i+1
        if s==' ' and j<n and INITIAL.fullmatch(TOKEN[prefix[j]]):
            s+=TOKEN[prefix[j]]
            j+=1
        elif not TITLE.fullmatch(s):continue
        while j<n and REST.fullmatch(TOKEN[prefix[j]]):
            s+=TOKEN[prefix[j]]
            j+=1
        word=s[1:]
        if len(word)<3 or word in STOP or j>=n or not BOUND[prefix[j]]:continue
        ids=tuple(prefix[i:j])
        if tuple(TOK.encode(s,add_special_tokens=False).ids)!=ids:continue
        out.append((i,j,ids))
    return out

def book_validation():
    url=CBT+'NE/validation-00000-of-00001.parquet'
    records=[]
    for i,r in enumerate(parquet(url,'NE-validation.parquet')):
        q=r['question']
        assert q.count('XXXXX')==1
        left=(' '.join(r['sentences'])+' '+q.split('XXXXX')[0]).rstrip()
        full=TOK.encode(left,add_special_tokens=False).ids
        y=TOK.encode(' '+r['answer'],add_special_tokens=False).ids
        assert full+y==TOK.encode(left+' '+r['answer'],add_special_tokens=False).ids
        records.append(dict(doc=i,x=full[-T:],y=y,book=-1))
    order=np.random.default_rng(140173).permutation(len(records))[:384]
    return [records[i] for i in order]

def book_test():
    return [r for r in json.loads((CACHE/'cbt_cases.json').read_text()) if r['kind']=='original']

def wiki_test():
    seen=set()
    titles=[]
    found=[]
    url=SQUAD+'plain_text/validation-00000-of-00001.parquet'
    for i,row in enumerate(parquet(url,'squad-validation.parquet')):
        text=row['context']
        ident=mark(text)
        if ident in seen:continue
        seen.add(ident)
        if row['title'] not in titles:titles.append(row['title'])
        tokens=TOK.encode(text,add_special_tokens=False).ids
        for start,end,word in spans(tokens):
            if start<20 or len(word)<2:continue
            prefix=tokens[max(0,start-T):start]
            if 1 in prefix or 1 in word:continue
            if not any(w==word and len(prefix)-pos>=8 for pos,j,w in spans(prefix)):continue
            found.append(dict(doc=i,book=titles.index(row['title']),x=prefix,y=list(word)))
            break
    return found,titles

def materialize():
    wiki,titles=wiki_test()
    sources=dict(develop=book_validation(),books=book_test(),wikipedia=wiki)
    metadata={'wiki_topics':titles}
    rows=[]
    for part,data in sources.items():
        path=CACHE/f'phrase-{part}.json'
        write_json(path,data)
        assert len({r['doc'] for r in data})==len(data)
        for r in data:
            options=[w for i,j,w in spans(r['x'])]
            rows.append(dict(part=part,doc=r['doc'],group=r['book'],prefix_tokens=len(r['x']),
                 word_tokens=len(r['y']),mentions=len(options),names=len(set(options)),
                 in_prefix=int(tuple(r['y']) in options),sha=rowhash(r['x']+r['y'])))
        selected=[r for r in rows if r['part']==part]
        metadata[part]=dict(n=len(data),groups=dict(Counter(r['book'] for r in data)),
            multi=sum(r['word_tokens']>=2 for r in selected),in_prefix=sum(r['in_prefix'] for r in selected),
            any_option=sum(r['names']>0 for r in selected),sha=sha(path))
        print(part,{k:v for k,v in metadata[part].items() if k!='groups'},flush=True)
    ref=PHRASE/'cases.csv'
    with open(ref,'w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata['sha']=sha(ref)
    metadata['sources']={name:sha(CACHE/name) for name in ('NE-validation.parquet','NE-test.parquet','squad-validation.parquet')}
    write_json(PHRASE/'sources.json',metadata)

def load_phrases(part):
    file=CACHE/f'phrase-{part}.json'
    assert sha(file)==json.loads((PHRASE/'sources.json').read_text())[part]['sha']
    return json.loads(file.read_text())
if __name__=='__main__':materialize()
