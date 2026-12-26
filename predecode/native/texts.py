"""One fixed tokenizer per model. Validation and confirmation use different records."""
from source import *
import numpy as np
from tokenizers import Tokenizer
import pyarrow.parquet as pq
def stories():
    name='data/validation-00000-of-00001-869c898b519ad725.parquet'
    repo='datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/'
    return download('https://huggingface.co/'+repo+name,BASE/'short.parquet')
def data(split):
    if split in ['train','test','validation']:
        url='Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'+split+'-00000-of-00001.parquet'
    elif split=='news':
        url='fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet'
    else:raise KeyError(split)
    return download('https://huggingface.co/datasets/'+url,Path('cache')/('w2-'+split+'.parquet'))
def corpus(split):
    if split.startswith('story'):
        p=stories()
        lo,hi={'storycal':(0,1000),'storydev':(1000,2000),'storytest':(2000,11000)}[split]
    else:p=data(split);lo,hi=0,None
    for i,b in enumerate(pq.ParquetFile(p).iter_batches(batch_size=512,columns=['text'])):
        for j,s in enumerate(b[0].to_pylist(),start=i*512):
            if j<lo:continue
            if hi is not None and j>=hi:return
            if s.strip():yield j,s.strip()+'\n'
def tokens(m,split,n,T,offset=0,seed=421):
    u=[];limit=n*T+offset
    if split=='noise':
        u=np.random.default_rng(seed).integers(0,m.tok.get_vocab_size(with_added_tokens=False),size=limit,dtype='int64')
    elif split=='blank':
        u=np.full(limit,0,dtype='int64')
    else:
        for i,s in corpus(split):
            u+=m.tok.encode(s,add_special_tokens=False).ids
            if len(u)>=limit:break
    assert len(u)>=limit
    a=np.asarray(u[offset:limit],dtype='int64').reshape(n,T)
    return a
if __name__=='__main__':
    print(stories(),sha(stories()),pq.ParquetFile(stories()).metadata.num_rows)
