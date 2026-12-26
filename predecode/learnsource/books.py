"""Human-text check on CBT-NE, retaining the left context only. No options at inference."""
from external import *
from collections import Counter
import csv
STOP=set('''The She Her His Him They Their Them Those This These That There Here And Or But Then When Who How What Why Where Which Whom With Without Now Before After Just Only Also Yes No Not Do Did Does Can May Would Could Should Have Had Has Was Were Are Is For From Into Out Over Under Suddenly Once Every Everyone Nobody None Nothing Away All Some Any Many Little One Two Three First Last Well Let Please You Your Our Old New Down Upon Long Look Now Come Never While Its Will More Must Such Presently Said And If Now Oh Ah Still Soon Like Very Quite However Neither Much Another Back Thus Perhaps Though Great Again Certainly Even Being Else Yet Always Such Each Ever Than Really That Then Other Say Sure Myself Good There Home Now Next Take Tell Think Father Mother Sir Madam Miss Mrs Master Mister Room Grandmother Grandfather Dear Doctor King Queen Lady Lord Aunt Uncle Prince Princess'''.split())
CAP=re.compile(r'(?<![A-Za-z])([A-Z][a-z]{2,})(?![A-Za-z])')
WORD=re.compile('[a-z]+')
def bookkey(text):
    return ' '.join(WORD.findall(text.lower()))
def replace_visible(text,seed):
    # Pure function of the visible prompt and a deterministic seed, without any label input.
    seen=[]
    for match in reversed(list(CAP.finditer(text))):
        word=match.group()
        if word in STOP or word in seen:continue
        seen.append(word)
        if len(seen)==len(POOL['test']):break
    aliases=np.random.default_rng(seed).permutation(POOL['test'])
    mapping={w:TOK.decode([int(v)]).strip() for w,v in zip(seen,aliases)}
    return CAP.sub(lambda match:mapping.get(match.group(),match.group()),text),mapping

def make_cases():
    url=CBT+'NE/test-00000-of-00001.parquet'
    raw=CBT+'raw/test-00000-of-00001.parquet'
    books=[(r['title'],bookkey(r['content'])) for r in parquet(raw,'books.parquet')]
    # Match exact normalized word 8-grams to books, and compute conservative 96-token overlap blocks.
    index={}
    for book,(_,text) in enumerate(books):
        tokens=text.split()
        for start in range(0,len(tokens)-7,4):
            key=' '.join(tokens[start:start+8])
            if key not in index:index[key]=(book,start)
            elif index[key][0]!=book:index[key]=(-1,-1)
    records=[]
    audit=[]
    for num,row in enumerate(parquet(url,'NE-test.parquet')):
        q=row['question']
        assert q.count('XXXXX')==1,(num,q)
        prefix=(' '.join(row['sentences'])+' '+q.split('XXXXX')[0]).rstrip()
        # Assign an overlap block using only the source text before the gap.
        words=bookkey(prefix).split()
        matches=[index.get(' '.join(words[i:i+8]),(-1,-1)) for i in range(len(words)-7)]
        counts=Counter(b for b,p in matches if b>=0)
        best=max(counts,key=counts.get) if counts else -1
        pos=max([p for b,p in matches if b==best],default=-1)
        seed=1199+num
        renamed,table=replace_visible(prefix,seed)
        answer=row['answer']
        assert answer and answer==answer.strip()
        firsthash=rowhash(TOK.encode(prefix,add_special_tokens=False).ids)
        for tag,text,target in [('original',prefix,answer),('changed',renamed,table.get(answer))]:
            if target is None:continue
            u=TOK.encode(text,add_special_tokens=False).ids
            y=TOK.encode(' '+target,add_special_tokens=False).ids
            assert u+y==TOK.encode(text+' '+target,add_special_tokens=False).ids,(num,target)
            x=u[-T:]
            if tag=='changed':
                assert len(y)==1
                names=set(x[p] for p in visible_names(x) if x[p] in POOL['test'])
                if y[0] not in names or len(names)<2:continue
            records.append(dict(kind=tag,doc=num,book=best,location=pos,x=x,y=y))
            audit.append(dict(kind=tag,doc=num,book=best,location=pos,prefix_hash=firsthash,
                              tokens=len(x),answer_tokens=len(y),sequence_hash=rowhash(x+y)))
    assert sum(r['kind']=='original' for r in records)==2500
    write_json(CACHE/'cbt_cases.json',records)
    with open('cbt-index.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit[0]));writer.writeheader();writer.writerows(audit)
    meta=dict(used='cam-cst/cbt@72b5c46b1248e3316360f0f2f0b2c39e773b68e4',ne_sha=sha(CACHE/'NE-test.parquet'),
              raw_sha=sha(CACHE/'books.parquet'),index=sha('cbt-index.csv'),cache=sha(CACHE/'cbt_cases.json'),
              titles={b:title for b,(title,_) in enumerate(books)},counts={tag:dict(Counter(r['book'] for r in records if r['kind']==tag))
                for tag in ('original','changed')})
    write_json('cbt-source.json',meta)
    print(json.dumps(meta,indent=2))
if __name__=='__main__':make_cases()
