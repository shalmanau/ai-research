"""Fresh marked positions with several capitalized proposals, from previously unused titles."""
from rank_loss import *
from segment_overlap import prior_data,ngrams
import urllib.request,re

WORKS={1342:'Pride and Prejudice',1661:'The Adventures of Sherlock Holmes',345:'Dracula',
      55:'The Wonderful Wizard of Oz',35:'The Time Machine',76:'Adventures of Huckleberry Finn',
      84:'Frankenstein',1400:'Great Expectations'}

def obtain(number,title):
    path=CACHE/f'pg{number}.txt'
    url=f'https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt'
    if not path.exists():
        body=urllib.request.urlopen(url,timeout=30).read(2000000)
        assert 50000<len(body)<2000000
        path.write_bytes(body)
    text=path.read_text(encoding='utf-8-sig')
    assert 'Language: English' in text[:3500] and title in text[:3500]
    start=re.search(r'^\*\*\* START OF .*?PROJECT GUTENBERG.*?\*\*\*\s*$',text,re.M|re.I)
    stop=re.search(r'^\*\*\* END OF .*?PROJECT GUTENBERG.*?\*\*\*\s*$',text,re.M|re.I)
    assert start and stop and start.end()<stop.start()
    return ' '.join(text[start.end():stop.start()].split()),dict(id=number,title=title,url=url,source_sha=sha(path))

def past_tokens():
    previous=prior_data()
    past={gram for name,rows in previous.items() if name!='stories' for row in rows for gram in ngrams(row,24)}
    for part in ('train','dev','books','wiki'):
        for row in load('segment-'+part)['tokens']:past.update(ngrams(row,24))
    return past

def index():
    previous=past_tokens()
    meta=dict(past_chains=len(previous),works=[])
    records=[];rows=[]
    for number,title in WORKS.items():
        text,info=obtain(number,title)
        seq=TOK.encode(text,add_special_tokens=False).ids
        left,right=math.ceil(len(seq)*.05),int(len(seq)*.95)
        proposals=[(i,j) for i,j,w in spans(seq) if i>=left+T and j<right and len(w)>=2]
        order=np.random.default_rng(37499+number).permutation(len(proposals))
        occupied=np.zeros(len(seq),bool)
        count=prior_count=seen_count=0
        for k in order:
            i,j=proposals[k]
            if occupied[i-T:j+1].any() or 1 in seq[i-T:j+1]:continue
            x=seq[i-T:i]
            visible={word for _,_,word in spans(x)}
            if len(visible)<2:continue
            if any(g in previous for g in ngrams(seq[i-T:j+1],24)):
                prior_count+=1
                continue
            y=seq[i:j]
            occupied[i-T:j+1]=True
            assert y==TOK.encode(TOK.decode(y),add_special_tokens=False).ids
            n=len(records)
            records.append(dict(book=number,doc=n,x=x,y=y))
            present=int(tuple(y) in visible)
            rows.append(dict(doc=n,book=number,offset=i,answer_pieces=len(y),
                  proposals=len(visible),correct_in_left=present,sha=rowhash(x+y)))
            count+=1;seen_count+=present
            if count==128:break
        info.update(n=count,present=seen_count,book_pieces=len(seq),skipped_common24=prior_count)
        meta['works'].append(info)
        print('new title',title,count,seen_count,prior_count,flush=True)
    file=RANK/'cases.csv'
    dest=CACHE/'rank-independent.json'
    write_json(dest,records);write_rows(file,rows)
    meta.update(sha=sha(file),cache_sha=sha(dest),n=len(records))
    target=RANK/'material.json'
    if target.exists():assert meta==json.loads(target.read_text())
    write_json(target,meta)

def collect(seed):
    for start in SEEDS:assert (RANK/f'selection-{start}.json').exists()
    path=CACHE/'rank-independent.json'
    assert sha(path)==json.loads((RANK/'material.json').read_text())['cache_sha']
    records=json.loads(path.read_text())
    net=restored(seed,ADDRESSES)
    test=prompts(net,records[:6])
    counter=prompts(net,records[:6],True)
    for x,y in zip(test,counter):
        assert x['rules']==y['rules'] and x['proposals']==y['proposals']
        assert x['lex']['words']==y['lex']['words']
        np.testing.assert_allclose(x['lex']['stats'],y['lex']['stats'],rtol=0.,atol=1.e-8)
        for k,v in x['ledger'].items():np.testing.assert_allclose(v,y['ledger'][k],rtol=0.,atol=1.e-8)
    print('future perturbation checked',seed,flush=True)
    acquire(net,'independent',records)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--index',action='store_true')
    args.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    ns=args.parse_args()
    if ns.index:index()
    else:
        for seed in ns.seed:
            collect(seed)
            gc.collect()
