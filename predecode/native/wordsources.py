"""BJ. Separate annotations from the network and supply only causal token prefixes to the readout."""
from external import *
from dataclasses import dataclass
import re,unicodedata as ud,collections
VREV='5953bd97664b64b95754f299b2309ecfbfbe81b9'
for key,split in [('lambval','validation'),('lambtest','test')]:
    DATASETS[key]=('cimec/lambada',VREV,f'plain_text/{split}-00000-of-00001.parquet')
HASHES=dict(lambval='dc06d2ead0fc40bd0845936d6b2375f00396d7baac92d8335707d6a68b3d25a9',
            lambtest='9ec8a3b32099a8bb590515352e09a9fc790e044162c6d1af35c26efd810860e9',
            lambada='99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7')
def fingerprint(s):
    k=''.join(c for c in ud.normalize('NFKC',s).casefold() if c.isalnum())
    return hashlib.sha256(k.encode()).hexdigest()[:20]
@dataclass
class Last:
    i:int
    seq:list
    n:int
    group:str
    overlap:bool
    seen:bool
    starts:bool
    cluster:str
    @property
    def length(self):return len(self.seq)-self.n
    @property
    def correct(self):return self.seq[self.n:]
def build(tokenizer,key,n=None):
    assert key in HASHES
    comparison=set()
    if key=='lambval':
        for k in ('lambtest','lambada'):
            assert sha(getset(k))==HASHES[k]
            comparison.update(fingerprint(q['text']) for q in rows(k))
    p=getset(key);assert sha(p)==HASHES[key]
    src=list(rows(key));which=np.arange(len(src))
    if n:which=np.random.default_rng(411736).permutation(which)[:n]
    examples=[];disagreements=[]
    for i in which:
        line=src[i];dest=line['text']
        head,tail=dest.rsplit(' ',1)
        en=lambda x:tokenizer.encode(x,add_special_tokens=False).ids
        early=en(head);word=en(' '+tail);allids=en(dest)
        if early+word!=allids:disagreements.append(int(i))
        assert early and word and len(early)+len(word)<1024
        group=fingerprint(dest)
        copy=any(early[j:j+len(word)]==word for j,w in enumerate(early) if w==word[0])
        entry=Last(int(i),early+word,len(early),group,group in comparison,copy,tail[0].isupper(),str(line.get('domain','')))
        examples.append(entry)
    print(key,len(examples),'target ids',sum(e.length for e in examples),'duplicates',len(examples)-len(set(e.group for e in examples)),
          'overlap',sum(e.overlap for e in examples),'boundary disagreements',len(disagreements),flush=True)
    return examples
def groups(examples,budget):
    batch=[]
    for r in sorted(examples,key=lambda q:(len(q.seq),q.i)):
        if batch and (1+len(batch))*len(r.seq)>budget:
            yield batch;batch=[]
        batch.append(r)
    if batch:yield batch
def encode(batch):
    u=np.zeros((len(batch),max(len(e.seq)-1 for e in batch)),dtype='int64')
    take=[];past=[];target=[]
    for i,e in enumerate(batch):
        u[i,:len(e.seq)-1]=e.seq[:-1]
        for j in range(e.n,len(e.seq)):
            take.append(i*u.shape[1]+j-1)
            past.append(e.seq[:j]);target.append(e.seq[j])
    assert len(past)==sum(e.length for e in batch)
    return u,np.array(take),past,np.array(target,dtype='int64')
if __name__=='__main__':
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    for name in ['lambada','lambval','lambtest']:
        z=build(tok,name)
        print(name,len(set(q.cluster for q in z)),collections.Counter(q.length for q in z))
