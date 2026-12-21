"""Rebuild compact measurement cache from pinned public resources."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import requests
from tokenizers import Tokenizer
import onnxruntime as rt

DATA='https://huggingface.co/datasets/google-research-datasets/paws-x/resolve/4cd8187c404bda33cb1f62b49b001115862acf37/'
MODEL='https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/'
def get(url,filename,digest):
    p=Path('cache')/filename
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        r=requests.get(url,timeout=180)
        r.raise_for_status()
        p.write_bytes(r.content)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest, filename
    return str(p)

def main():
    hashes=dict(en='fdb1e43f1068cf0cec955327cfdedc2d3065f15d3cd673c9d0002e6e87cc7915',
                fr='98844ef252bf38c42cbbf144ec30984c9e54c4c204d0e777c083831130593f4b',
                de='9f50249f813edbde93aa86668775779671457aee6b0fa334d1acd5d8d9f83fe6',
                zh='cdae3237c12a49165aacf489d3ab60b832b7672e7775abf937a1495f3ab75c80')
    data={l:pd.read_parquet(get(DATA+l+'/test-00000-of-00001.parquet',l+'.parquet',h)).set_index('id')
          for l,h in hashes.items()}
    y=pd.concat([d.label for d in data.values()],axis=1)
    ids=np.random.default_rng(42).permutation(y.index[(y==1).all(axis=1)])[:880]
    tok=Tokenizer.from_file(get(MODEL+'tokenizer.json','tokenizer.json','2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8'))
    tok.enable_padding(pad_id=tok.token_to_id('<pad>'),pad_token='<pad>')
    tok.enable_truncation(max_length=128)
    options=rt.SessionOptions()
    options.intra_op_num_threads=1
    model=rt.InferenceSession(get(MODEL+'onnx/model_quint8_avx2.onnx','model_quint8_avx2.onnx','98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'),options,providers=['CPUExecutionProvider'])
    out={'ids':ids}
    for l in data:
        for j in [1,2]:
            texts=data[l].loc[ids,'sentence'+str(j)].tolist()
            vec=[]
            for i in range(0,len(ids),16):
                batch=tok.encode_batch(texts[i:i+16])
                mask=np.array([b.attention_mask for b in batch],np.int64)
                x=np.array([b.ids for b in batch],np.int64)
                h=model.run(None,dict(input_ids=x,attention_mask=mask,token_type_ids=np.zeros_like(x)))[0]
                v=(h*mask[:,:,None]).sum(1)
                vec.extend(v/np.linalg.norm(v,axis=1,keepdims=True))
            name=l+str(j)
            out[name]=np.array(vec,np.float32)
            out['len'+name]=np.array([len(t) for t in texts])
            print(name,len(vec),flush=True)
    np.savez_compressed('measurements.npz',**out)

if __name__=='__main__':
    main()
