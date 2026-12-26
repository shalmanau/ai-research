"""Language modelling on held-out English Wikipedia + out-of-domain newswire."""
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
import time,os,json,tempfile,hashlib,math,random,requests
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,torch as t,torch.nn as nn,torch.nn.functional as F
os.environ['TOKENIZERS_PARALLELISM']='false'
cache=Path('cache') if Path('cache').is_dir() else Path(tempfile.mkdtemp())
out=Path('data') if Path('data').is_dir() else Path('.')
def get(split):
    if split=='news':
        key='fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet'
    else:
        key='Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'+split+'-00000-of-00001.parquet'
    file=cache/('w2-'+split+'.parquet')
    if not file.exists():
        for i in range(5):
            try:
                r=requests.get('https://huggingface.co/datasets/'+key,timeout=100)
                r.raise_for_status();file.write_bytes(r.content);break
            except Exception:
                if i==4:raise
                time.sleep(i+1)
    return [s.strip()+'\n' for s in pq.read_table(file,columns=['text']).column(0).to_pylist() if s.strip()]
def corpus(size=4096):
    train=get('train')
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(train,trainer=trainers.BpeTrainer(vocab_size=size,special_tokens=['[MASK]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    tok.save(str(out/'ring-tokenizer.json'))
    print('vocab',tok.get_vocab_size(),hashlib.sha256((out/'ring-tokenizer.json').read_bytes()).hexdigest(),flush=True)
    data={}
    for split in ['train','validation','test','news']:
        rows=train if split=='train' else get(split)
        v=np.array([i for enc in tok.encode_batch(rows) for i in enc.ids],dtype=np.int64)
        print(split,len(v),hashlib.sha256(v.tobytes()).hexdigest(),flush=True)
        assert v.min()>0 and v.max()<size
        data[split]=t.from_numpy(v)
    return data
