from dataset import *
from collections import Counter
import math
def words(text):
    return Counter(plain(text).split())
def counts(what='training'):
    p=cache/(what+'.json.gz')
    if p.exists():
        return Counter(json.load(gzip.open(p)))
    if what=='training':
        m=Counter()
        for split in ['train','news']:
            for batch in pq.ParquetFile(get(split+'.parquet')).iter_batches(batch_size=4096,columns=['text']):
                m.update(plain(' '.join(batch[0].to_pylist())).split())
    elif what=='external':
        import requests
        url='https://raw.githubusercontent.com/wolfgarbe/SymSpell/master/SymSpell/frequency_dictionary_en_82_765.txt'
        r=requests.get(url,timeout=60);r.raise_for_status()
        print('SymSpell',len(r.content),hashlib.sha256(r.content).hexdigest(),flush=True)
        m=Counter()
        for l in r.content.decode('utf-8-sig').splitlines():
            w,n=l.rsplit(' ',1)
            if re.fullmatch('[a-z]+',w):m[w]=int(n)
    else:raise KeyError(what)
    with gzip.open(p,'wt') as f:json.dump(m,f)
    return m
if __name__=='__main__':
    for name in ['training','external']:
        c=counts(name);print(name,len(c),sum(c.values()),flush=True)
