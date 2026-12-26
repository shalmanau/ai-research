"""Pin public EarlyStop-Audit (MIT) from Ali Mohsin. No corpus text in reports."""
import json,sys,hashlib,time,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('cache/caucus')
DS='Ali-001-ch/earlystop-causal-forced-exit-audit'
REV='49d42ba8592226b6cdf21843809303c04fe80b36'
FILES=dict(
    r1='r1_1.5b_math_causal_v2.jsonl',ot='ot3_1.5b_math_causal_v2.jsonl',
    ace='acereason_7b_math_causal_v2.jsonl',gpqa='gpqa_7b_12k_causal_redacted.jsonl')
def get(key):
    ROOT.mkdir(exist_ok=True,parents=True)
    name=FILES[key]
    p=ROOT/name
    if not p.exists():
        for i in range(4):
            try:
                r=requests.get('https://huggingface.co/datasets/'+DS+'/resolve/'+REV+'/'+name,timeout=60)
                r.raise_for_status()
                assert len(r.content)<30*2**20
                json.loads(r.content.splitlines()[0])
                tmp=p.with_suffix('.partial')
                tmp.write_bytes(r.content)
                tmp.replace(p)
                break
            except Exception:
                if i==3:raise RuntimeError('failed on '+name) from None
                time.sleep(2**i)
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    pin=Path(__file__).with_name('receipts.json')
    if pin.exists():assert digest==json.loads(pin.read_text())[key]['sha256']
    return p,digest
def objects(tag):
    with get(tag)[0].open() as f:
        for line in f:yield json.loads(line)
def inspect(k):
    p,dig=get(k)
    with p.open() as f:n=sum(1 for line in f)
    x=next(objects(k))
    print(k,n,list(x) if k in ['r1','gpqa'] else '',flush=True)
    if k in ['r1','gpqa']:
        print('checkpoint',k,{i:type(v).__name__ for i,v in x['checkpoints'][0].items()},flush=True)
    return dict(file=p.name,n=n,sha256=dig)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as ex:rec=dict(zip(FILES,ex.map(inspect,FILES)))
    pin=Path(__file__).with_name('receipts.json')
    if not pin.exists():pin.write_text(json.dumps(rec,indent=2)+'\n')
