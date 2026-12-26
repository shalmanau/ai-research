"""Causal replay state. Answer strings are opaque equality keys. Labels are kept separate."""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import numpy as np
from caucus.public import objects,FILES
DEV=('aime24','brumo25')
TEST=('aime25','hmmt25_feb')
MATH=('r1','ot','ace')
def token(*x):
    return int.from_bytes(sha256(str(tuple(x)).encode('utf-8')).digest()[:8],'big')>>1
def key(c):
    value=(c['live_answer'] or '').strip().casefold()
    return token('answer',value) if value else 0
def i64(a):return np.array(a,dtype='i8')
def f64(a):return np.array(a,dtype='f8')
@dataclass
class Votes:
    answer:np.ndarray
    conf:np.ndarray
    entropy:np.ndarray
    chunk:np.ndarray
    reads:np.ndarray
    gen:np.ndarray
    time:np.ndarray
    def subset(self,keep):
        return Votes(*(np.where(keep,getattr(self,k),0) for k in self.__annotations__))
    def take(self,J):
        return Votes(*(np.take_along_axis(getattr(self,k),J,1) for k in self.__annotations__))
    def cols(self,k):
        return Votes(*(getattr(self,z)[:,:k] for z in self.__annotations__))
class Corpus:
    def __init__(self,tag,part='dev'):
        assert part in ('dev','test','transfer') and (tag=='gpqa')==(part=='transfer')
        self.tag=tag;self.part=part
        splits=dict(dev=DEV,test=TEST,transfer=('gpqa_diamond',))[part]
        groups=defaultdict(list)
        for t in objects(tag):
            if t['split_name'] not in splits:continue
            groups[(t['split_name'],t['question_uid'])].append(t)
        ids=sorted(groups)
        self.n=len(ids);self.seeds=4 if tag=='gpqa' else 8
        self.ids=['%016x'%token('uid',*x) for x in ids]
        self.splits=[x[0] for x in ids]
        assert self.n==(198 if tag=='gpqa' else 60)
        rows=[]
        for x in ids:
            assert len(groups[x])==len(set(t['seed'] for t in groups[x]))==self.seeds
            rows.extend(sorted(groups[x],key=lambda t:token('tie',*x,t['seed'])))
        self.limit=12288 if tag=='gpqa' else 32768
        self.grid=i64(sorted({c['nominal_tokens'] for t in rows for c in t['checkpoints'] if not c['is_final']}))
        self.end=i64([t['think_token_count'] for t in rows])
        self.truncated=i64([not t['has_end_think'] for t in rows])
        self.original=f64([t['orig_is_correct' if tag=='gpqa' else 'scorio_is_correct'] for t in rows])
        shape=(len(rows),len(self.grid)+2);fill=lambda:np.zeros(shape,dtype='i8')
        self.s=Votes(fill(),fill().astype(float),fill().astype(float),fill().astype(float),fill(),fill(),fill())
        self.y=fill()
        self.conflicts=0
        self.max_snap=0
        for i,t in enumerate(rows):
            if i%self.seeds==0:seen={}
            cp=t['checkpoints']; assert len(cp)>=1 and cp[-1]['is_final'] and sum(c['is_final'] for c in cp)==1
            g=self.grid[self.grid<self.end[i]]
            assert [c['nominal_tokens'] for c in cp[:-1]]==list(g)
            for j,c in enumerate(cp,1):
                at=self.end[i] if c['is_final'] else c['nominal_tokens']
                if c['is_final']:j=-1
                assert 0<=c['prefix_tokens']<=at
                self.max_snap=max(self.max_snap,at-c['prefix_tokens'])
                k=key(c);y=int(c['live_is_correct']);assert k or not y
                if k in seen and seen[k]!=y:self.conflicts+=1
                seen[k]=y
                self.s.answer[i,j]=k
                self.s.conf[i,j]=float(c['first_tok_prob'] or 0)
                self.s.chunk[i,j]=float(c['chunk_conf'] or 0)
                self.s.entropy[i,j]=float(c['eat_entropy_nats'] or 0)
                self.s.reads[i,j]=1
                self.s.gen[i,j]=c['forced_exit_n_tokens']
                self.s.time[i,j]=at
                self.y[i,j]=y
        assert np.isfinite(self.s.conf).all() and np.isfinite(self.s.entropy).all()
        assert (self.s.gen>=0).all()
    def batch(self,width):
        return Race(self,width)
class Race:
    def __init__(self,ds,k):
        self.ds=ds;self.k=k
        choices=i64(list(combinations(range(ds.seeds),k)))
        self.m=len(choices); self.n=ds.n*self.m
        self.q=np.repeat(np.arange(ds.n),self.m)
        self.tr=(choices[None]+np.arange(ds.n)[:,None,None]*ds.seeds).reshape(-1,k)
        self.end=ds.end[self.tr]
        self.rank=np.argsort(self.end,kind='stable',axis=1)
        self.ordered=np.take_along_axis(self.end,self.rank,1)
        self.rows=np.arange(self.n)
        self.flat=lambda x:np.broadcast_to(x,self.n)
        self.zero=self.flat(0)
    def lookup(self,time,partial=True):
        """End notices up to this clock only. The tie order of live streams is independent of future lengths."""
        time=self.flat(time)
        cp=np.searchsorted(self.ds.grid,time,side='right') if partial else self.zero
        j=np.where(self.end<=time[:,None],-1,cp[:,None])
        v=Votes(*(getattr(self.ds.s,k)[self.tr,j] for k in Votes.__annotations__))
        assert np.all(v.time<=time[:,None])
        oracle=self.ds.y[self.tr,j]
        return v,oracle
    def sort(self,v,y,at=None):
        # At time at, all not-yet-completed streams tied, preserving random seed rank.
        j=self.rank if at is None else np.argsort(np.minimum(self.end,self.flat(at)[:,None]+1),kind='stable',axis=1)
        return v.take(j),np.take_along_axis(y,j,axis=1)
    def compute(self,time):
        return np.minimum(self.end,self.flat(time)[:,None]).sum(1)
    def mean(self,x):
        return np.broadcast_to(x,self.n).reshape(self.ds.n,-1).mean(1)
    def simultaneous(self,n):
        return self.ordered[:,n-1]
if __name__=='__main__':
    for tag in MATH:
        d=Corpus(tag)
        print(tag,d.ids[:1],d.n,d.s.answer.shape,d.conflicts,d.max_snap,d.end.min(),d.end.max(),flush=True)
        for w in range(1,5):
            r=d.batch(w);at=r.simultaneous(1)
            v,y=r.lookup(at);v,y=r.sort(v,y,at)
            assert np.all(v.time[:,0]==at)
