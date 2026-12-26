"""BN. Verifiable input contracts for the releasable Ouro checkpoint."""
from items import *
import json
TOKEN='e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944'
def tokenizer():
    fp=download('https://huggingface.co/IFM/LoopedLM-P1-dense-ouro-336b/resolve/e87db19b5e9d5bc188ca2230e0299f260ba579ee/tokenizer/tokenizer.json',BASE/'ouro-tokenizer.json')
    assert sha(fp)==TOKEN
    return Tokenizer.from_file(str(fp))
TASKS=dict(lambada=5153,easy=2376,arc=1172,hella=1024,human=164,mbpp=500)
def cases(tok,key,n=None):
    records=examples(tok,key,n or TASKS[key],maxlen=2048)
    ip=hashlib.sha256()
    for r in records:ip.update(np.array([r.sample,r.choice,r.label,r.prefix,r.chars,r.cut]+r.sequence,'<i4').tobytes())
    contract=dict(count=len(records),tasks=len(set(r.sample for r in records)),
        groups=len(set(r.cluster for r in records)),maxid=max(max(r.sequence) for r in records),
        positions=sum(r.size for r in records),tokens=sum(len(r.sequence) for r in records),
        maxlen=max(len(r.sequence) for r in records),sha=ip.hexdigest(),parquet=sha(getset(key)))
    assert contract['maxid']<250624
    if n is None:assert contract['tasks']==TASKS[key]
    return records,contract
if __name__=='__main__':
    tok=tokenizer()
    plan={}
    for key in TASKS:
        _,plan[key]=cases(tok,key)
    path=Path('reports/native/ourdata')
    path.mkdir(parents=True,exist_ok=True)
    (path/'contract.json').write_text(json.dumps(plan,indent=2))
