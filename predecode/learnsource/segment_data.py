"""Nonoverlapping next-token windows. All evaluation events are ordinary text positions."""
from prepare import *
from external import CBT,SQUAD,parquet
from collections import Counter
import csv,re,urllib.error

SEG=HERE/'segments'
SEG.mkdir(exist_ok=True)
WIKI='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet'

def books(split):
    f='books.parquet' if split=='test' else 'books-valid.parquet'
    return [(v['title'],' '.join(v['content'].split())) for v in parquet(CBT+f'raw/{split}-00000-of-00001.parquet',f)]

def wikitext():
    rows=[];title=None;body=[]
    for r in parquet(WIKI,'wiki-2-raw-test.parquet'):
        line=r['text'].strip()
        if not line:continue
        if re.fullmatch(r'= [^=]+ =',line):
            if title and body:rows.append((title,' '.join(body)))
            title=line[2:-2];body=[]
        elif not line.startswith('='):body.append(' '.join(line.split()))
    if title and body:rows.append((title,' '.join(body)))
    assert len(rows)>=10
    return rows

def fallback():
    old={int(v) for v in load('wikipedia')['doc']}
    seen=set()
    out=[]
    for i,r in enumerate(parquet(SQUAD+'plain_text/validation-00000-of-00001.parquet','squad-validation.parquet')):
        sig=mark(r['context'])
        if sig in seen:continue
        seen.add(sig)
        if i not in old:out.append((r['title'],' '.join(r['context'].split())))
    return out

def pieces(items,used,seed):
    titles=list(dict.fromkeys(k for k,_ in items))
    chunks=[];duplicates=0
    for doc,(title,text) in enumerate(items):
        ids=TOK.encode(text,add_special_tokens=False).ids
        for start in range(0,len(ids)-T,T+1):
            segment=ids[start:start+T+1]
            if 1 in segment:continue
            sig=rowhash(segment[:-1])
            if sig in used:
                duplicates+=1;continue
            used.add(sig)
            chunks.append((titles.index(title),doc,start,segment))
    order=np.random.default_rng(seed).permutation(len(chunks))
    return [chunks[i] for i in order],titles,duplicates

def ordinary(used,n):
    last=int(load('freshguard')['doc'].max())
    seen={mark(doc) for doc in documents('val')}
    out=[]
    for doc,text in enumerate(documents('train')):
        tag=mark(text)
        if tag in seen:continue
        seen.add(tag)
        if doc<=last:continue
        x=TOK.encode(text,add_special_tokens=False).ids
        if len(x)<=T or 1 in x[:T+1]:continue
        sig=rowhash(x[:T])
        if sig in used:continue
        used.add(sig)
        out.append((doc,doc,0,x[:T+1]))
        if len(out)==n:break
    assert len(out)==n
    return out

def build():
    meta={}
    raw=books('validation')
    rawtest=books('test')
    assert not {s[0] for s in raw}&{s[0] for s in rawtest}
    used=set()
    for part in ('train','test','many','dev','guard','guard_dev','freshguard','wikipedia'):
        d=load(part)
        used.update(rowhash(v[:n]) for v,n in zip(d['x'],d['len']))
    for part in ('develop','books','wikipedia'):
        used.update(rowhash(r['x']) for r in json.loads((CACHE/f'phrase-{part}.json').read_text()))
    meta['excluded_prefixes']=len(used)
    alltrain,train_titles,train_duplicates=pieces(raw,used,46912)
    alltest,book_titles,test_duplicates=pieces(rawtest,used,47913)
    source=WIKI
    try:
        wiki=wikitext()
        wiki_sha=sha(CACHE/'wiki-2-raw-test.parquet')
    except (OSError,ValueError,AssertionError) as err:
        print('WikiText unavailable',type(err).__name__,str(err),flush=True)
        wiki=fallback()
        source=SQUAD+'plain_text/validation-00000-of-00001.parquet'
        wiki_sha=sha(CACHE/'squad-validation.parquet')
    articles,wiki_titles,wiki_duplicates=pieces(wiki,used,48914)
    assert len(alltrain)>=1664 and len(alltest)>=1024 and len(articles)>=256
    parts=dict(train=alltrain[:1280],dev=alltrain[1280:1664],books=alltest[:1024],
               wiki=articles[:1024],stories=ordinary(used,512))
    meta.update(train_titles=train_titles,book_titles=book_titles,wiki_titles=wiki_titles,
                train_duplicates=train_duplicates,book_duplicates=test_duplicates,wiki_duplicates=wiki_duplicates,
                validation_sha=sha(CACHE/'books-valid.parquet'),test_sha=sha(CACHE/'books.parquet'),
                wiki_source=source,wiki_sha=wiki_sha)
    index=SEG/'cases.csv'
    with open(index,'w') as f:
        writer=csv.writer(f)
        writer.writerow(['part','row','group','document','offset','sha'])
        for name,rows in parts.items():
            dest=CACHE/f'segment-{name}.npz'
            np.savez_compressed(dest,tokens=np.asarray([u[-1] for u in rows],np.int16),topic=np.asarray([u[0] for u in rows]))
            meta[name]=dict(n=len(rows),groups=len(set(u[0] for u in rows)),sha=sha(dest))
            print(name,meta[name],flush=True)
            for i,(group,doc,pos,x) in enumerate(rows):
                writer.writerow([name,i,group,doc,pos,rowhash(x)])
    meta['sha']=sha(index)
    write_json(SEG/'material.json',meta)
    print('source',source,flush=True)
if __name__=='__main__':build()
