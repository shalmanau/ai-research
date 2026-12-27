"""A strong conventional backoff language model, with whole-window leave-one-out counts."""
from common import *
from dataclasses import dataclass
from functools import lru_cache

DISCOUNTS=(.5,.75)

def grams(tokens,k):
    n,w=tokens.shape
    out=np.zeros((n,w-k+1),dtype=np.int64)
    for i in range(k):
        out*=V
        out+=tokens[:,i:i+w-k+1]
    return out

def lookup(keys,values,requests):
    pos=np.minimum(np.searchsorted(keys,requests),len(keys)-1)
    return values[pos]*(keys[pos]==requests)

class Table:
    def __init__(self,keys,global_table=None,scale=0):
        self.keys,self.counts=np.unique(keys,return_counts=True)
        self.context,first,self.types=np.unique(self.keys//V,return_index=True,return_counts=True)
        self.total=np.add.reduceat(self.counts,first)
        if global_table is not None:
            # Distinct continuations disappear only when all their counts came from this row.
            prior=lookup(global_table.keys,global_table.counts,self.keys%scale)
            assert np.all(prior>=self.counts)
            self.types=np.add.reduceat((prior==self.counts).astype('int64'),first)
    def query(self,keys):
        h=keys//V
        return [lookup(self.keys,self.counts,keys),lookup(self.context,self.total,h),lookup(self.context,self.types,h)]

class CountSource:
    def __init__(self,training):
        self.n=len(training)
        self.total=np.bincount(training[:,1:].flatten(),minlength=V)+.1
        self.tables={k:Table(grams(training,k)) for k in (2,3,4)}
    def scores(self,tokens,omit=False):
        y=tokens[:,1:].astype(np.int64)
        n=self.n
        p=self.total[y]/self.total.sum()
        if omit:
            assert len(y)>=n and T==y.shape[1]
            row=y[:n]+V*np.arange(n)[:,None]
            _,indices,freq=np.unique(row,return_inverse=True,return_counts=True)
            p[:n]=(self.total[y[:n]]-freq[indices].reshape(row.shape))/(self.total.sum()-T)
        values={(1,0.):p}
        current={d:p.copy() for d in DISCOUNTS}
        for k,table in self.tables.items():
            seq=grams(tokens,k)
            counts=table.query(seq)
            if omit:
                rows=seq[:n]+V**k*np.arange(n,dtype='int64')[:,None]
                within=Table(rows,table,V**k).query(rows)
                for a,b in zip(counts,within):
                    a[:n]-=b
                    assert np.all(a>=0)
            hits,total,distinct=counts
            assert np.all((hits<=total)&(distinct<=total))
            for d,work in current.items():
                part=work[:,k-2:]
                part[:]=np.where(total==0,part,((hits-d).clip(min=0.)+d*distinct*part)/np.maximum(total,1))
                values[(k,d)]=work.copy()
        for v in values.values():assert np.isfinite(v).all() and (v>0).all() and (v<=1.).all()
        return values

@lru_cache(maxsize=2)
def learned(n):
    return CountSource(load('segment-train',n)['tokens'])

def data_priors(part,n):
    return learned(n).scores(load('segment-'+part)['tokens'],part=='train')

def verify():
    from collections import Counter,defaultdict
    raw=load('segment-train',12)['tokens'].astype(np.int64)
    n=8
    test=CountSource(raw[:n])
    count=0;worst=0.
    for omit in (False,True):
        prob=test.scores(raw,omit)
        for i in (0,1,6,9,10):
            # Deliberately use a different, direct recounting implementation here.
            raw_tables=[defaultdict(Counter) for _ in range(4)]
            for j,text in enumerate(raw[:n]):
                if omit and j==i:continue
                for pos in range(1,len(text)):
                    for l in range(min(3,pos)+1):raw_tables[l][tuple(text[pos-l:pos])][text[pos]]+=1
            targets=raw_tables[0][()]
            unigram=np.asarray([targets[k]+.1 for k in range(V)])
            unigram/=unigram.sum()
            for pos in (1,2,3,4,19,32,55,78,87,96):
                for (k,d),pred in prob.items():
                    r=unigram.copy()
                    for l in range(1,min(k,pos+1)):
                        key=tuple(raw[i,pos-l:pos])
                        counter=raw_tables[l][key]
                        if not counter:continue
                        total=sum(counter.values())
                        r*=d*len(counter)/total
                        for w,c in counter.items():r[w]+=(c-d)/total
                    assert abs(r.sum()-1.)<2.e-12
                    err=abs(float(pred[i,pos-1])-r[raw[i,pos]])
                    assert err<1.e-12
                    worst=max(worst,err)
                    count+=1
    print('ngram direct equality',count,'max discrepancy',worst,flush=True)
def timing():
    """Cost of the very same frequency construction and grid used by segment_extended.py."""
    import csv,time
    records=[]
    splits={p:load('segment-'+p)['tokens'] for p in ('train','dev','books','wiki','stories')}
    for n in (128,1280):
        sizes=[('build',n),('train',n),('train',1280),('dev',384),('books',1024),('wiki',1024),('stories',512)]
        for part,count in dict.fromkeys(sizes):
            elapsed=[];cpu=[]
            for _ in range(3):
                a=time.monotonic();c=time.process_time()
                if part=='build':table=CountSource(splits['train'][:n])
                else:result=table.scores(splits[part][:count],omit=part=='train')
                cpu.append(time.process_time()-c);elapsed.append(time.monotonic()-a)
                if part!='build':
                    assert len(result)==7 and len(next(iter(result.values())))==count
                    del result
            records.append(dict(windows=n,part=part,scored=count,targets=count*T,
                      median_cpu=np.median(cpu),median_seconds=np.median(elapsed)))
    with (HERE/'segments'/'ngram-timing.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)

if __name__=='__main__':
    verify()
    if '--timing' in sys.argv:timing()
