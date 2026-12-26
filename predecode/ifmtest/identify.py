"""Reproduce the native IFM holdout fingerprints. Downloads the pinned, public tokenizer in RAM.
Reads existing cache/{w2-validation,w2-test,w2-news}.parquet. Does not read model weights.
"""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import requests,pyarrow.parquet as pq,hashlib,json
DIR=Path(__file__).resolve().parents[1]
def sha(a):return hashlib.sha256(np.asarray(a,'<i8').tobytes()).hexdigest()
url='https://huggingface.co/IFM/LoopedLM-P1-dense-middle-336b/resolve/38a1464ce82cbb68e3d088fc2b87e5b2c5427482/tokenizer/tokenizer.json'
obj=requests.get(url,timeout=60)
assert obj.ok and hashlib.sha256(obj.content).hexdigest()=='e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944'
tok=Tokenizer.from_str(obj.content.decode('utf-8'))
assert tok.token_to_id('<|begin_of_text|>')==0
d={}
for split in ('validation','test','news'):
    a=[]
    for txt in pq.read_table(DIR/'cache'/f'w2-{split}.parquet',columns=['text'])['text'].to_pylist():
        if txt.strip():
            a+=tok.encode(txt.strip()+'\n',add_special_tokens=False).ids
        if len(a)>=768:break
    raw=np.array(a[:768]).reshape(6,128)
    for name in ([split,'validation_bos'] if split=='validation' else [split]):
        z=raw if name==split else np.pad(raw,((0,0),(1,0)))
        d[name]={n:dict(ids_sha=sha(z[:n]),targets_sha=sha(raw[:n,5:])) for n in (1,2,3,6)}
print(json.dumps(d,indent=2))
