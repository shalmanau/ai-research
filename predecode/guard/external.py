"""Independent, public teacher outputs retokenized consistently. Export hashes and counts only."""
from guard.data import CACHE,checksum,path,pq,requests,Counter,np,json,hashlib,time
from guard.rank_assets import TOK,BIG,BIG_REV,receive
from pathlib import Path
from tokenizers import Tokenizer
from collections import defaultdict
import struct
QDS='inference-optimization/dflash-code-multilingual-teacher-responses-qwen235b'
QREV='12c36a26afc2d65985096a702122e02e93361766'
QSHA='3273d153f478f3a61085a136b5011fe5c44c216eae84a0416426cdb375ae6c04'
HDS='HuggingFaceH4/instruction-pilot-outputs-greedy'
HREV='ed57db6f9caafce2d4708a19bd6c6d0e6e7980eb'
HSHA='8255d9c5db23fb98d23268bf31a5ca9883abaae3f6ecada2c8fdbf9e00da6916'
SIZE=41943040
def fetch_teacher():
    f=CACHE/'t235-first.jsonl'
    if not f.exists():
        url=f'https://huggingface.co/datasets/{QDS}/resolve/{QREV}/data.jsonl'
        dst=f.with_suffix('.partial')
        for k in range(5):
            try:
                with requests.get(url,headers={'Range':f'bytes=0-{SIZE-1}'},stream=True,timeout=(15,100)) as response:
                    response.raise_for_status()
                    if response.status_code==206:assert response.headers['Content-Range'].startswith('bytes 0-')
                    with dst.open('wb') as out:
                        for chunk in response.iter_content(2**19):
                            out.write(chunk[:SIZE-out.tell()])
                            if out.tell()==SIZE:break
                assert checksum(dst)==QSHA
                dst.replace(f);break
            except Exception:
                if k==4:raise RuntimeError('teacher download failed') from None
                time.sleep(2**k)
    assert checksum(f)==QSHA
    return f
def teach(f):
    with f.open('rb') as z:
        for b in z:
            if not b.endswith(b'\n'):continue
            item=json.loads(b)
            if not item.get('prompt') or not item.get('response'):yield '', '';continue
            yield '<|im_start|>user\n'+item['prompt']+'<|im_end|>\n<|im_start|>assistant\n',item['response']
def digest(b):
    return hashlib.sha256(b).hexdigest()
def pack(stream,tok,part,tag):
    fn=CACHE/(part+'.bin')
    seen=set();count=Counter();temp=fn.with_suffix('.part')
    t=time.monotonic()
    with temp.open('wb') as out:
        for p,r in stream:
            count['source']+=1
            if not p or not r:count['empty']+=1;continue
            a=np.array(tok.encode(p,add_special_tokens=False).ids,dtype='<i4')
            b=np.array(tok.encode(r,add_special_tokens=False).ids,dtype='<i4')
            if not len(a) or not len(b):count['empty']+=1;continue
            ident=int(digest(a.tobytes())[:16],16)
            if ident in seen:count['duplicate']+=1;continue
            if len(a)+len(b)>200000:raise ValueError('input needs extended cache bounds')
            seen.add(ident)
            out.write(struct.pack('<IIIQ',tag,len(a),len(b),ident))
            out.write(a.tobytes());out.write(b.tobytes())
            count['valid']+=1;count['tokens']+=len(b)
    temp.replace(fn)
    print(part,dict(count),'s',round(time.monotonic()-t,2),flush=True)
    return dict(counts=dict(count),sha256=checksum(fn))
def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    token=receive(f'https://huggingface.co/{BIG}/resolve/{BIG_REV}/tokenizer.json',
              CACHE/'q3-small'/'q3-target-tokenizer.json',TOK)
    tok=Tokenizer.from_file(str(token))
    z=path(HDS,HREV,'data/train-00000-of-00001-f40ef26d63443455.parquet')
    assert checksum(z)==HSHA
    h4=defaultdict(list)
    for row in pq.read_table(z,use_threads=False).to_pylist():
        for out in row['outputs']:h4[out['model']].append((row['prompt'],out['output']))
    receipts={}
    for i,model in enumerate(sorted(h4)):
        name='h4-%02d'%i
        receipts[name]=dict(model=model,**pack(h4[model],tok,name,5))
    receipts['t235']=dict(model=QDS,**pack(teach(fetch_teacher()),tok,'t235',4))
    report=Path('guard/external.json')
    if report.exists():assert json.loads(report.read_text())==receipts
    else:report.write_text(json.dumps(receipts,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
