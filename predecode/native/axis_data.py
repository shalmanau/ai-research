"""BO. Exact input contracts, the same source rows across tokenizers for all new corpora."""
from texts import Tokenizer,get,BASE,download,sha,np,pq
from pathlib import Path
import hashlib,json,sys
FILES={
    'imdb':('stanfordnlp/imdb','e6281661ce1c48d982bc483cf8a173c1bbeb5d31','plain_text/test-00000-of-00001.parquet','text'),
    'bills':('FiscalNote/billsum','3d8510441c06a3d9dfb32eb0d7f80151730bcc4f','data/test-00000-of-00001.parquet','text'),
    'xsum':('EdinburghNLP/xsum','7d4d486c2f8ef850b1a11aead99b894ff3dd7da9','data/test-00000-of-00001.parquet','document')
}
def file(task):
    name,rev,part,_=FILES[task]
    return download(f'https://huggingface.co/datasets/{name}/resolve/{rev}/{part}',BASE/f'bo-{task}.parquet')
def dataset(task):
    f=file(task);src=FILES[task][3]
    table=pq.read_table(f,columns=[src])[src].to_pylist()
    return table,sha(f)
def en(tok,text):return tok.encode(text,add_special_tokens=False).ids
def signature(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
def stacked(lists):
    return hashlib.sha256(b''.join(np.asarray([len(q)]+q,dtype='<i8').tobytes() for q in lists)).hexdigest()

def select(task,toks,count=48,T=96):
    texts,digest=dataset(task)
    g=np.random.default_rng({'imdb':49043,'bills':873061,'xsum':231215}[task])
    chosen=[];kept=set();values={k:[] for k in toks}
    for idx in g.permutation(len(texts)):
        s=texts[idx].strip()
        length=len(s)
        a=''.join(s.casefold().split())[:256]
        if len(a)<180 or a in kept:continue
        row={k:en(tok,s[:4096]) for k,tok in toks.items()}
        if min(map(len,row.values()))<T:continue
        for k,r in row.items():values[k].append(r[:T])
        kept.add(a);chosen.append(int(idx))
        if len(chosen)==count:break
    assert len(chosen)==count
    return dict(rows=chosen,length=T,examples=len(texts),sha=digest,inputs={k:signature(v) for k,v in values.items()})

def regenerate(task,tok,tag,contract):
    texts,sha0=dataset(task);item=contract[task];T=item['length']
    assert item['sha']==sha0 and item['examples']==len(texts)
    mat=np.array([en(tok,texts[j].strip()[:4096])[:T] for j in item['rows']])
    assert signature(mat)==item['inputs'][tag]
    assert mat.shape==(len(item['rows']),T)
    return mat

# These prompts intentionally put the only distinguishing token in the initial slot.
NAMES="""Paul John Mary Jack Henry Bill Sam Claire Max Sue Peter Jane Ben George Tom Sarah William James Mark Robert Steve Alice Bob Emma
Fred Mike Luke Richard Carl Jim Michael Jake Brian Ryan Daniel Matt Dan Chris Alex David Adam Sally Anna Lucy Oliver Liam Grace Kate
Sophie Charles Harry Joe Frank Rachel Victoria Thomas Nick Sophia Emily Linda Betty Jill Maria Ben Jacob Arthur Alan Robert Steve
Louis Marcus Mario Jean Eric James Patrick Alexander Andrew Diana Jessica Charlie Nancy Julia Rose Chris Susan Nelson Eve Rebecca
Alexandra Tony Tim Edward Harry Luke Barry Bob Lisa Paul Scott Jacob Keith Amy Nina Hector Grace Rose Helen Nicole Wendy Tom Anthony
Daniel Ray Richard Thomas Maria Kong Carl Tom Nancy David Keith Larry Wayne Edward Mary Martha Sarah Jeff Justin Alan Laura Peter
Natalie Jack Julie Beth Joseph Jessica Jacob Michael Bill Christina Monica Elizabeth Catherine Linda Sarah Laura Nicholas Jonathan
James Joshua Martin Stephen Charles Andy Frank Oscar Kenneth Benjamin George William Karen Alex Daniel Tom Brian Maria Anna Rose Emma"""
TEMPLATES=[
    (' is my dog’s name. My dog is named','dog'),
    (' is the first name of the author. The author’s first name is','author'),
    (' was the only person in the room. The only person there was','room'),
    (' is the name of our new teacher. Our teacher is called','teacher'),
    ('. If you repeat the word at the start of this line, you get','repeat'),
    (' won the race. The winner of the race was','race'),
]
def namelist(toks,n=48):
    available=list(dict.fromkeys(NAMES.split()))
    accepted=[a for a in available if all(len(en(tok,' '+a))==1 and len(en(tok,a))==1 for tok in toks.values())]
    print('shared one-token names',len(accepted),flush=True)
    assert len(accepted)>=n
    return np.random.default_rng(901816).permutation(accepted)[:n].tolist()

def names(tok,parts):
    bank=np.array([en(tok,' '+k)[0] for k in parts])
    rows=[];targets=[];codes=[]
    for j,(end,code) in enumerate(TEMPLATES):
        for i,k in enumerate(parts):
            for style in ('raw','space','later'):
                p={'raw':'','space':' ','later':'The answer is ' }[style]+k+end
                seq=en(tok,p)
                assert en(tok,p+' '+k)==seq+[int(bank[i])]
                ix={'raw':0,'space':0,'later':len(en(tok,'The answer is'))}[style]
                assert seq[ix]==(en(tok,k)[0] if style=='raw' else bank[i])
                assert len(seq)<32
                rows.append(seq);targets.append(i);codes.append((j,style,i))
    return rows,np.asarray(targets),bank,codes

def build():
    import ourdata
    toks={'muon':Tokenizer.from_file(str(get('llama','tokenizer.json'))),'ouro':ourdata.tokenizer()}
    contract={}
    for task in FILES:
        c=select(task,toks);contract[task]=c
        print(task,c['examples'],len(c['rows']),c['sha'],c['inputs'],flush=True)
    parts=namelist(toks)
    markers={}
    for tag,tok in toks.items():
        rows,targets,bank,codes=names(tok,parts)
        markers[tag]=dict(n=len(rows),sequences=stacked(rows),bank=signature(bank),targets=signature(targets),
                          max_length=max(map(len,rows)))
        print(tag,markers[tag],flush=True)
    contract['names']=dict(parts=parts,markers=markers)
    root=Path('reports/native/axis')
    root.mkdir(exist_ok=True,parents=True)
    (root/'inputs.json').write_text(json.dumps(contract,indent=2))
if __name__=='__main__':build()
