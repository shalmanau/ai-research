"""Two previously unevaluated English sources for the frozen fast-gating protocol."""
from external import *
import math,csv
SEG=HERE/'segments'
SPEED=HERE/'speed'
SOURCE='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet'
AUTHORS={1228:'Darwin',1497:'Plato',1232:'Machiavelli',2680:'Aurelius',3300:'Smith',132:'Sunzi'}
ALIASES=set()
FILE='wiki-2-raw-validation.parquet'

def wiki():
    old=json.loads((SEG/'material.json').read_text())['wiki_titles']
    items=[];title=None;body=[];removed=[]
    def finish():
        if title and body:
            if title in old:removed.append(title)
            else:items.append(dict(title=title,text=' '.join(body)))
    for row in parquet(SOURCE,FILE):
        s=row['text'].strip()
        if not s:continue
        if re.fullmatch(r'= [^=]+ =',s) and s[2:-2] not in ALIASES:
            finish()
            title=s[2:-2];body=[]
        elif not s.startswith('='):body.append(' '.join(s.split()))
    finish()
    assert len(items)>10
    return items,dict(source_sha=sha(CACHE/FILE),url=SOURCE,duplicates=removed,ignored=sorted(ALIASES))

def book(id_,author):
    dest=CACHE/f'pg{id_}.txt'
    url=f'https://www.gutenberg.org/cache/epub/{id_}/pg{id_}.txt'
    if not dest.exists():
        body=urllib.request.urlopen(url,timeout=40).read(6000000)
        assert 50000<len(body)<6000000
        dest.write_bytes(body)
    text=dest.read_text(encoding='utf-8-sig')
    assert 'Language: English' in text[:3500] and author in text[:3500]
    title=re.search(r'^Title: (.*?)$',text,re.M)[1].strip()
    start=re.search(r'^\*\*\* START OF .*?PROJECT GUTENBERG.*?\*\*\*\s*$',text,re.M|re.I)
    stop=re.search(r'^\*\*\* END OF .*?PROJECT GUTENBERG.*?\*\*\*\s*$',text,re.M|re.I)
    assert start and stop and start.end()<stop.start()
    return dict(id=id_,author=author,title=title,text=' '.join(text[start.end():stop.start()].split()),
                source_sha=sha(dest),url=url)

def substrings(buf):
    packed=np.asarray(buf,'<u2').tobytes()
    for pos in range(0,len(packed)-46,2):yield packed[pos:pos+48]

def previous():
    out=set()
    for part in ('train','dev','books','wiki'):
        for example in load('segment-'+part)['tokens']:out.update(substrings(example))
    return out

def encode_long(text):
    # Input has single spaces and no other whitespace. The ByteLevel pretokenizer
    # (add_prefix_space=False) associates a space with the following word.
    before=0
    pieces=[]
    while before<len(text):
        end=text.find(' ',before+50000)
        if end<0:end=len(text)
        block=text[before:end]
        ids=TOK.encode(block,add_special_tokens=False).ids
        assert TOK.decode(ids)==block
        pieces.append(np.asarray(ids,np.int16))
        before=end
    joined=np.concatenate(pieces)
    if len(pieces)>1:
        first=np.concatenate(pieces[:2])
        original=TOK.decode(first.tolist())
        assert np.array_equal(TOK.encode(original,add_special_tokens=False).ids,first)
    return joined

def sample(items,source,kind,old,rows):
    prior=set();bank=[]
    name='speed-'+kind
    drop_old=drop_seen=0
    docs=[]
    for group,item in enumerate(items):
        buf=encode_long(item.pop('text'))
        assert 1 not in buf
        if kind=='prose':a,b=math.ceil(len(buf)*.05),int(len(buf)*.95)
        else:a,b=0,len(buf)
        choices=[]
        for i in range(a,b-T,T+1):
            segment=buf[i:i+T+1]
            if any(key in old for key in substrings(segment)):
                drop_old+=1;continue
            key=rowhash(segment)
            if key in prior:
                drop_seen+=1;continue
            prior.add(key)
            choices.append((group,i,segment.copy()))
        count=len(choices)
        if kind=='prose':
            n=min(count,128)
            assert n>0
            choices=[choices[j*count//n] for j in range(n)]
        print(name,group,item['title'][:45],'candidates',count,'chosen',len(choices),flush=True)
        docs.append(dict(**item,group=group,available=count,book_tokens=len(buf)))
        bank.extend(choices)
        del buf
    if kind=='wiki':
        order=np.random.default_rng(296533).permutation(len(bank))
        bank=[bank[i] for i in order[:768]]
        assert len(bank)==768
    x=np.stack([row[-1] for row in bank])
    topic=np.asarray([r[0] for r in bank])
    for j,(group,pos,seq) in enumerate(bank):
        rows.append(dict(part=name,row=j,group=group,start=pos,sha=rowhash(seq)))
    dest=CACHE/f'segment-{name}.npz'
    np.savez_compressed(dest,tokens=x,topic=topic)
    return dict(n=len(bank),titles=len(np.unique(topic)),skipped_24=drop_old,duplicates=drop_seen,
                candidates=len(prior),source=source,documents=docs,sha=sha(dest))

def build():
    SPEED.mkdir(exist_ok=True)
    old=previous()
    info=dict(unique_previous_24=len(old))
    rows=[]
    items=[];missing=[]
    for number,author in AUTHORS.items():
        try:items.append(book(number,author))
        except (OSError,ValueError,AssertionError) as err:
            print('not available',number,type(err).__name__,str(err),flush=True)
            missing.append(number)
    assert len(items)>=4
    info['speed-prose']=sample(items,dict(missing=missing),'prose',old,rows)
    items,source=wiki()
    info['speed-wiki']=sample(items,source,'wiki',old,rows)
    index=SPEED/'cases.csv'
    with index.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    info['index_sha']=sha(index)
    write_json(SEG/'speed-sources.json',info)

if __name__=='__main__':
    if '--headers' in sys.argv:
        items,source=wiki()
        print(source)
        print([i['title'] for i in items])
    else:build()
