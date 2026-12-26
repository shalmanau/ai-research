"""Non-overlapping question IDs for a small human-data calibration study."""
from phrase_features import *
TRIE=HERE/'trie'
TRIE.mkdir(exist_ok=True)

def samples():
    dev=load_phrases('develop')
    omit={r['doc'] for r in dev}
    occupied={rowhash(r['x']) for r in dev+load_phrases('books')}
    url=CBT+'NE/validation-00000-of-00001.parquet'
    options=[]
    for i,r in enumerate(parquet(url,'NE-validation.parquet')):
        if i in omit:continue
        q=r['question']
        assert q.count('XXXXX')==1
        left=(' '.join(r['sentences'])+' '+q.split('XXXXX')[0]).rstrip()
        full=TOK.encode(left,add_special_tokens=False).ids
        x=full[-T:]
        tag=rowhash(x)
        if tag in occupied:continue
        occupied.add(tag)
        y=TOK.encode(' '+r['answer'],add_special_tokens=False).ids
        assert full+y==TOK.encode(left+' '+r['answer'],add_special_tokens=False).ids
        options.append(dict(doc=i,x=x,y=y,book=-1))
    order=np.random.default_rng(746394).permutation(len(options))
    n=min(1280,len(options)//10*10)
    train=[options[i] for i in order[:n]]
    assert n>=100 and not omit&{r['doc'] for r in train}
    file=TRIE/'cases.csv'
    with open(file,'w') as f:
        writer=csv.writer(f)
        writer.writerow(['order','validation_id','prefix_tokens','word_tokens','sha'])
        for j,r in enumerate(train):
            writer.writerow([j,r['doc'],len(r['x']),len(r['y']),rowhash(r['x']+r['y'])])
    write_json(TRIE/'samples.json',dict(eligible=len(options),n=n,small=n//10,excluded=len(omit),sha=sha(file)))
    print('training cases',len(train),'dev',len(dev),'eligible',len(options),flush=True)
    return dict(training=train,develop=dev)

def new_file(part,seed):
    return CACHE/f'trie-{part}-{seed}.json.gz'

def acquire(net,part,records):
    tic=time.monotonic()
    c=net[0]
    target=new_file(part,c.seed)
    meta=TRIE/f'records-{part}-{c.seed}.json'
    if target.exists() and meta.exists() and sha(target)==json.loads(meta.read_text())['sha']:return
    rows=[]
    for start in range(0,len(records),6):
        group=records[start:start+6]
        batch=prompts(net,group)
        for row in batch:
            k=row['rules']['cache']
            row['proposals']=[row['proposals'][k]] if k>=0 else []
            row['rules']={'cache':0 if k>=0 else -1}
            row['paths']=[]
        rows.extend(batch)
        if (start+6)%600==0:print('inputs',part,c.seed,start+6,round(time.monotonic()-tic,2),flush=True)
    use=[i for i,row in enumerate(rows) if row['proposals']]
    for start in range(0,len(use),12):
        ids=use[start:start+12]
        values=branches(c,[(records[i]['x'],rows[i]['proposals'][0],rows[i]['lex']) for i in ids])
        for i,v in zip(ids,values):rows[i]['paths']=[v]
    target.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),compresslevel=5,mtime=0))
    info=dict(seed=c.seed,n=len(records),proposals=len(use),time=time.monotonic()-tic,sha=sha(target))
    write_json(meta,info)
    print('trie collection',part,info,flush=True)

def trie_records(part,seed):
    if part in ('books','wikipedia'):return collected(part,seed)
    data=new_file(part,seed)
    assert sha(data)==json.loads((TRIE/f'records-{part}-{seed}.json').read_text())['sha']
    return json.loads(gzip.decompress(data.read_bytes()))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    parts=samples()
    for seed in args.parse_args().seed:
        net=restored(seed,ADDRESSES)
        for part,rows in parts.items():acquire(net,part,rows)
