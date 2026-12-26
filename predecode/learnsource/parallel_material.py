"""One story in several languages. Independent one-model-at-a-time predictions, no alignment."""
from common import *
import urllib.request,re,csv,math
RESULT=HERE/'segments'
RESULT.mkdir(exist_ok=True)
EDITION={'english':11,'german':19778,'french':55456,'italian':28371}

def fetch(lang,id_):
    dest=CACHE/f'pg{id_}.txt'
    url=f'https://www.gutenberg.org/cache/epub/{id_}/pg{id_}.txt'
    if not dest.exists():
        body=urllib.request.urlopen(url,timeout=30).read(2000000)
        assert 50000<len(body)<2000000
        dest.write_bytes(body)
    text=dest.read_text(encoding='utf-8-sig')
    assert f'Language: {lang.title()}' in text[:3500] and 'Lewis Carroll' in text[:3500]
    start=re.search(r'^\*\*\* START OF .*?PROJECT GUTENBERG.*?\*\*\*\s*$',text,re.M|re.I)
    stop=re.search(r'^\*\*\* END OF .*?PROJECT GUTENBERG.*?\*\*\*\s*$',text,re.M|re.I)
    assert start and stop and start.end()<stop.start()
    return ' '.join(text[start.end():stop.start()].split()),dict(id=id_,url=url,source_sha=sha(dest))

def build():
    meta={};table=[]
    widths=np.array([len(TOK.id_to_token(i)) for i in range(V)],int)
    for lang,id_ in EDITION.items():
        name='parallel-'+lang
        text,info=fetch(lang,id_)
        buf=np.asarray(TOK.encode(text,add_special_tokens=False).ids,np.int16)
        assert 1 not in buf and int(widths[buf].sum())==len(text.encode())
        a,b=math.ceil(len(buf)*.05),int(len(buf)*.95)
        possible=np.arange(a,b-T,T+1)
        n=min(256,len(possible))
        assert n>=128
        positions=possible[(np.arange(n)*len(possible)//n)]
        x=np.stack([buf[i:i+T+1] for i in positions])
        assert len({rowhash(z) for z in x})==len(x)
        lengths=widths[x[:,1:]].sum(1)
        topic=np.arange(n)*8//n
        dest=CACHE/f'segment-{name}.npz'
        np.savez_compressed(dest,tokens=x,topic=topic,bytes=lengths)
        for i,start in enumerate(positions):
            table.append(dict(edition=name,row=i,block=int(topic[i]),start=int(start),
                              nbytes=int(lengths[i]),sha=rowhash(x[i])))
        meta[name]=dict(**info,sha=sha(dest),n=n,available=int(len(possible)),
                        measured_bytes=int(lengths.sum()),book_tokens=len(buf))
        print(name,meta[name],flush=True)
    file=RESULT/'parallel-cases.csv'
    with file.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
    meta['cases_sha']=sha(file)
    write_json(RESULT/'parallel.json',meta)
if __name__=='__main__':
    if '--fetch' in sys.argv:
        for lang,id_ in EDITION.items():print(lang,fetch(lang,id_)[1],flush=True)
    else:build()
