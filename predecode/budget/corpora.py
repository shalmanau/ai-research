"""One fixed public data source and an independent validation shard. Tokenizer fitted on train only."""
import os,sys,time,json,gzip,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
import pyarrow.parquet as pq
from source import download,sha
ROOT=Path('cache/budget')
URL='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data/'
SPLITS={'train':'train-00000-of-00004-2d5a1467fff1081b.parquet','val':'validation-00000-of-00001-869c898b519ad725.parquet'}
def documents(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=['text']):
        for item in batch[0].to_pylist():
            if item and item.strip():yield item.strip()
def mark(line):
    return hashlib.sha256(' '.join(line.split()).casefold().encode()).digest()
def build_lex(corpus,n_vocab=4096,n=12000):
    from itertools import islice
    model=Tokenizer(models.BPE(unk_token='<unk>'))
    model.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    model.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=n_vocab,min_frequency=2,special_tokens=['<eos>','<unk>'],
                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
    model.train_from_iterator(islice(corpus,n),trainer=trainer,length=n)
    assert model.token_to_id('<eos>')==0 and model.get_vocab_size()==n_vocab
    return model
def encode(tok,corpus,cap):
    out=[];seen=0;count=0;batch=[];eos=tok.token_to_id('<eos>')
    def block():
        nonlocal seen
        for seq in tok.encode_batch(batch,add_special_tokens=False):
            out.extend(seq.ids);out.append(eos);seen+=1
        batch.clear()
    for doc in corpus:
        batch.append(doc)
        if len(batch)==256:block()
        if cap and len(out)>=cap:break
    if batch:block()
    arr=np.asarray(out[:cap],dtype=np.uint16)
    assert 1 not in arr and (cap is None or len(arr)==cap)
    return arr,seen
def source(split):
    p=download(URL+SPLITS[split],ROOT/(split+'.parquet'))
    print(split,'source',sha(p),flush=True)
    return p
def prepare(limit=50100000,held=1048576,lex=None,save=None,root=ROOT):
    root.mkdir(exist_ok=True,parents=True)
    valid=source('val');train=source('train')
    overlap=set(mark(line) for line in documents(valid));excluded=0
    def clean():
        nonlocal excluded
        for doc in documents(train):
            if mark(doc) in overlap:excluded+=1;continue
            yield doc
    if lex is None:tok=build_lex(clean())
    else:tok=Tokenizer.from_file(str(lex))
    if save:
        dest=Path(save);dest.mkdir(exist_ok=True,parents=True)
        tok.save(str(dest/'stories4096.json'))
    excluded=0
    a,na=encode(tok,clean(),limit)
    b,nb=encode(tok,documents(valid),held)
    assert len(b)>=held
    b=b[:held]
    meta=dict(tokenizer=hashlib.sha256(tok.to_str().encode()).hexdigest(),
              documents_omitted=excluded,train_docs=na,val_docs=nb,
              train_tokens=len(a),validation_tokens=len(b),train_digest=hashlib.sha256(a.tobytes()).hexdigest(),
              validation_digest=hashlib.sha256(b.tobytes()).hexdigest(),vocab=tok.get_vocab_size(),
              source_train=sha(train),source_val=sha(valid))
    if save:(Path(save)/'corpus.json').write_text(json.dumps(meta,indent=2))
    print('data',meta,flush=True)
    return a,b,meta
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='lex':
        folder=Path('budget');folder.mkdir(exist_ok=True,parents=True)
        val=source('val');train=source('train')
        skip=set(mark(line) for line in documents(val))
        t=build_lex((doc for doc in documents(train) if mark(doc) not in skip))
        t.save(str(folder/'stories4096.json'))
        print('tokenizer',sha(folder/'stories4096.json'))
    elif mode=='pilot':
        a,b,meta=prepare(2210000,131072,lex='budget/stories4096.json')
        np.savez(ROOT/'pilot.npz',train=a,val=b)
