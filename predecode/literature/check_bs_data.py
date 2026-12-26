"""BS: label and visible-prefix audit, independent of all model scores."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from collections import defaultdict,Counter
import re,csv,json,hashlib,unicodedata

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'cache/native'
SHA={'cf':'c7b37802e6ae381998dadac86e8fe89e241c29c356f67448a1700227dd7ba22c',
     'countries':'6ea83ddbc641eaacb19b98d80a43685bfaecfc7f8dcd4a7aa9634b762a4d9b78',
     'tok':'6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b'}


def save(name,items):
    with (HERE/f'bs-{name}.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)


def load(name):
    fp=BASE/(f'facts-{name}.parquet' if name!='tok' else 'LoopLM-Llama3Arch-2x10-Muon/tokenizer.json')
    assert hashlib.sha256(fp.read_bytes()).hexdigest()==SHA[name]
    return (Tokenizer.from_file(str(fp)) if name=='tok' else pq.read_table(fp,use_threads=False).to_pylist())


def norm(s):
    return ''.join(k for k in unicodedata.normalize('NFKC',s).casefold() if k.isalnum())


def datasets():
    countries={}
    for x in load('countries'):
        a,b=x['country'],x['capital']
        if a in countries:assert countries[a]==b
        countries[a]=b
    assert len(countries)==196 and 'France' in countries
    del countries['France']
    data={'countries':[('countries',a,'The capital of '+a+' is',b) for a,b in countries.items()]}
    cf=[[],[],[]]
    for row in load('cf'):
        r=row['requested_rewrite']
        subject=r['subject'];y=r['target_true']['str']
        prompts=[r['prompt'].format(subject),*row['paraphrase_prompts']]
        assert len(prompts)==3
        for seq,p in zip(cf,prompts):
            seq.append((r['relation_id'],subject,p,y))
    assert len(cf[0])==2191
    for i,seq in enumerate(cf):data['counterfact-'+str(i)]=seq
    for key in ['subject','answer','pair']:
        a,b=[{dict(subject=norm(u),answer=norm(y),pair=(norm(u),norm(y)))[key] for _,u,_,y in panel}
             for panel in [data['countries'],cf[0]]]
        print('overlap',key,len(a),len(b),len(a&b),flush=True)
    return data


def lex(panel,rows,tok):
    encode=lambda prompt:tuple(tok.encode(prompt,add_special_tokens=False).ids)
    store=[];collisions=defaultdict(set)
    for r,u,p,y in rows:
        a=encode(p);b=encode(' '+y)
        assert a and b
        collisions[p].add(y)
        seen=bool(re.search(r'(?<!\w)'+re.escape(y)+r'(?!\w)',p,re.IGNORECASE))
        overlap=bool(re.search(r'(?<!\w)'+re.escape(y)+r'(?!\w)',u,re.IGNORECASE))
        store.append(dict(relation=r,subject=u,prompt=p,answer=b,first=b[:1],seen=seen,in_subject=overlap,
             first_seen=b[0] in a,multiple=len(b)>1,boundary=encode(p+' '+y)!=a+b,bos=128000 in a+b))
    res=dict(panel=panel,n=len(rows),relations=len(set(x['relation'] for x in store)),
             subjects=len(set(x['subject'] for x in store)),prompts=len(collisions),
             ambiguous=sum(len(q)>1 for q in collisions.values()))
    for key in ['multiple','boundary','bos','seen','first_seen','in_subject']:
        res[key]=sum(x[key] for x in store)
    print(res,flush=True)
    return store,res


def counts(panel,rows,key):
    by=defaultdict(list)
    for x in rows:by[x['relation']].append(x)
    out=[]
    for group,rr in sorted(by.items()):
        freq=Counter(x[key] for x in rr)
        within=defaultdict(Counter)
        for x in rr:within[x['subject']][x[key]]+=1
        strict=tie=expected=covered=0.
        for x in rr:
            local=freq-within[x['subject']]
            if not local:continue
            rule=max(local.values());k=sum(v==rule for v in local.values())
            y=x[key]
            tie+=(local[y]==rule)/k
            strict+=int(local[y]==rule and k==1)
            expected+=local[y]/sum(local.values())
            covered+=1
        n=len(rr)
        out.append(dict(panel=panel,target=key,relation=group,n=n,labels=len(freq),subjects=len(within),
             covered=int(covered),oracle=max(freq.values()),strict=strict,majority=tie,draw=expected))
    n=sum(x['n'] for x in out);c=sum(x['covered'] for x in out)
    res=dict(panel=panel,target=key,total=n,eligible=c,unique=len(set(x[key] for x in rows)),
         oracle=sum(x['oracle'] for x in out)/n,**{k:sum(x[k] for x in out)/c for k in ['majority','strict','draw']})
    print(res,flush=True)
    return out,res


if __name__=='__main__':
    data=datasets();tok=load('tok')
    diagnostics=[];groups=[];summary=[]
    for key,rows in data.items():
        records,s=lex(key,rows,tok);diagnostics.append(s)
        for target in ['first','answer']:
            g,v=counts(key,records,target)
            groups.extend(g);summary.append(v)
    save('audit',diagnostics);save('labels',summary);save('groups',groups)
