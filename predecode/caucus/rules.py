"""Replay a race of independent chains. Returned policies can only see observed summaries."""
from typing import NamedTuple
import numpy as np
from caucus.traces import Votes,Race
FIELDS=('correct','work','until','reads','reply','depth','invalid','early','cut_first','correct_when_cut')
def take(x,j):return x[np.arange(len(x)),j]
def counts(answer,weight=1):
    return sum((answer==answer[:,i:i+1])*(answer!=0)*(weight if np.isscalar(weight) else weight[:,i:i+1]) for i in range(answer.shape[1]))
def pick(v,method='majority'):
    good=v.answer!=0
    if method=='conf':score=counts(v.answer,v.conf)
    elif method=='maxconf':score=v.conf
    elif method=='lowent':score=-v.entropy
    elif method=='majority-conf':score=counts(v.answer)+.25*v.conf
    elif method=='chunk':score=v.chunk
    elif method=='majority':score=counts(v.answer)
    else:raise KeyError(method)
    return np.argmax(np.where(good,score,-1e20),axis=1)
def supported(v,n=2):
    return counts(v.answer).max(1)>=n
def settled(v,remain):
    """First-in-time tiebreak. Can no other answer, including a new one, still win?"""
    c=counts(v.answer)
    j=c.argmax(1);m=c.max(1);a=take(v.answer,j)
    earlier=np.arange(v.answer.shape[1])[None,:]<j[:,None]
    other=(v.answer!=a[:,None]) & (v.answer!=0)
    # A new answer necessarily follows the current winner. An earlier existing rival wins ties.
    rival=np.where(other,c+earlier,0).max(1)
    return (m>0)&(m>=rival+remain)
class Account(NamedTuple):
    reads:np.ndarray
    reply:np.ndarray
    rounds:np.ndarray
    span:np.ndarray
    def add(self,v,cond=True):
        return Account(self.reads+v.reads.sum(1)*cond,self.reply+v.gen.sum(1)*cond,
                       self.rounds+v.reads.max(1)*cond,self.span+v.gen.max(1)*cond)
def cost(r):return Account(*[r.zero]*4)
def record(r,t,bill,v,y,j=None,early=0):
    t=r.flat(t);j=pick(v) if j is None else j
    a=take(v.answer,j)
    ok=take(y,j)
    cut=r.ds.truncated[take(r.tr,r.rank[:,0])]
    return np.column_stack((ok,r.compute(t),t,bill.reads,bill.reply,
                            bill.span+16*bill.rounds,a==0,r.flat(early),cut,cut*ok))
def mix(g,a,b):return g[:,None]*a+(1-g[:,None])*b
class Trial:
    def __init__(self,r):
        self.r=r;self.methods={}
        self.v,self.y=r.sort(*r.lookup(r.ordered[:,-1]))
        self.first=r.ordered[:,0]
        self.stop=r.ordered[:,-1]
        self.first_v,self.first_y=r.sort(*r.lookup(self.first),self.first)
        self.complete=r.ordered<=self.first[:,None]
        self.first_key=self.v.answer[:,0]
        self.first_bill=cost(r).add(self.v.cols(1))
        self.fast=record(r,self.first,self.first_bill,self.v.cols(1),self.y[:,:1])
    def put(self,name,x):
        key=f'w{self.r.k}/{name}'
        assert key not in self.methods
        self.methods[key]=x.reshape(self.r.ds.n,self.r.m,len(FIELDS)).mean(1)
    def finish(self,m,how='majority'):
        r=self.r;v=self.v.cols(m);j=pick(v,how)
        return record(r,r.simultaneous(m),cost(r).add(v),v,self.y[:,:m],j)
    def early(self,m,cond='exact'):
        r=self.r;end=self.finish(m)
        for i in range(m-1,1,-1):
            v=self.v.cols(i)
            if cond=='exact':fire=settled(v,m-i)
            if cond=='match':fire=supported(v)
            if cond=='pair':fire=(v.answer[:,-1]==v.answer[:,-2])&(v.answer[:,-1]!=0)
            end=mix(fire,self.finish(i),end)
        return end

    def classical(self):
        r=self.r;k=r.k
        self.put('first',self.fast)
        if k<2:return
        for m in range(2,k+1):
            for how in ('majority','conf','maxconf','lowent','majority-conf','chunk'):
                self.put(f'first{m}-{how}',self.finish(m,how))
            if m>=3:self.put(f'first{m}-settled',self.early(m))
        if k>=3:
            for c in ('pair','match'):self.put(c,self.early(k,c))
            fallback=self.early(3)
            for x in (.45,.6,.75,.9,.95,.975,.99,.995,.999,.9999):
                fire=(self.v.conf[:,0]>=x)&(self.first_key!=0)
                self.put(f'conf-{x}',mix(fire,self.fast,fallback))
            for x in (1024,2048,3072,4096,6144,8192,12288,16384):
                self.put(f'time-{x}',mix(self.first<=x,self.fast,fallback))
            for x in (.7,.8,.85,.9,.925,.95,.975,.99):
                self.put(f'chunk-{x}',mix(self.v.chunk[:,0]>=x,self.fast,fallback))
        a=self.first_v
        # Spend a single read on every stream at first completion. No later identities for ties.
        for how in ('majority','conf','maxconf','majority-conf'):
            self.put('simultaneous-'+how,record(r,self.first,cost(r).add(a),a,self.first_y,pick(a,how)))
    def caps(self):
        r=self.r;k=r.k
        for t in r.ds.grid:
            v,y=r.sort(*r.lookup(t),at=t)
            for how in (('majority',) if k==1 else ('majority','conf','maxconf')):
                at=np.minimum(t,self.stop)
                self.put(f'cap-{t}-{how}',record(r,at,cost(r).add(v),v,y,pick(v,how)))
        if k<2:return
        for stride,start in ((1,512),(2,1024),(4,2048),(8,4096),(1,4096),(2,8192)):
            for need in ([2] if k==2 else [2,3]):
                done=r.zero.astype(bool);buf=np.zeros((r.n,len(FIELDS)))
                b=cost(r);prev=np.zeros((r.n,k),int)
                for t in list(r.ds.grid[r.ds.grid>=start][::stride])+[int(r.ds.end.max())]:
                    at=np.minimum(t,self.stop)
                    v,y=r.lookup(t);new=v.time>prev
                    b=b.add(v.subset(new));prev=v.time
                    v,y=r.sort(v,y,at=t)
                    q=supported(v,need)|(self.stop<=t)
                    ix=q&~done
                    if ix.any():
                        result=record(r,at,b,v,y)
                        buf[ix]=result[ix]
                    done|=q
                    if done.all():break
                assert done.all()
                self.put(f'grid-{start}-{stride}-{need}',buf)

    def confirm(self):
        r=self.r;first=self.first_key;v=self.first_v
        # First plus still-live partials only. Independent ties have already finished.
        partial=v.subset(~self.complete)
        h=((partial.answer==first[:,None])&(first[:,None]!=0)).sum(1)
        fallback=self.early(3)
        bill=cost(r).add(partial)
        def once(mask):
            extra=np.column_stack((r.zero,r.zero,r.zero,bill.reads,bill.reply,
                                      bill.rounds*16+bill.span,r.zero,mask,r.zero,r.zero))
            return mix(mask,self.fast,fallback)+extra
        for minimum in (1,2):
            self.put(f'partial-{minimum}',once(h>=minimum))
        # Same expected rate and same audit cost, independent of evidence (aggregate only).
        freq=(h>=1).mean()
        self.put('placebo-rate',once(r.flat(freq)))
        # Permute questions within contest; the donor's reached state uses recipient's time.
        # Only live recipient slots can vote. The donor itself cannot reveal unseen future.
        pn=np.zeros(r.n)
        size=r.ds.n//len(set(r.ds.splits))
        for off in range(1,min(11,size)):
            donor=r.q//size*size+(r.q+off)%size
            stream=donor[:,None]*r.ds.seeds+(r.tr%r.ds.seeds)
            idx=np.where(r.ds.end[stream]<=self.first[:,None],-1,
                         np.searchsorted(r.ds.grid,self.first,side='right')[:,None])
            val=np.where(r.end>self.first[:,None],r.ds.s.answer[stream,idx],0)
            pn+=((val==first[:,None])&(first[:,None]!=0)).any(1)
        self.put('placebo-other',once(pn/min(10,size-1)))
        oracle=(self.fast[:,0]>=fallback[:,0])
        self.put('oracle-first-or-three',once(oracle))
        self.diag={
            'first_hit':self.fast[:,0], 'fallback_hit':fallback[:,0],
            'fire':h>=1,'first_hit_fire':self.fast[:,0]*(h>=1),
            'flip_back':(self.fast[:,0]==1)&(fallback[:,0]==0),
            'fix':(self.fast[:,0]==0)&(fallback[:,0]==1),
            'fix_lost':(self.fast[:,0]==0)&(fallback[:,0]==1)&(h>=1),
            'flip_saved':(self.fast[:,0]==1)&(fallback[:,0]==0)&(h>=1),
            'not_finished':(~self.complete).any(1),
            'usable':(partial.answer!=0).any(1)}
        # A second policy: at each finish, settle on first completed candidate with any support.
        # Terminal ties are charged together, eligible first. Reuse unchanged provisional reads.
        done=np.zeros(r.n,bool);buf=np.zeros((r.n,len(FIELDS)))
        b=cost(r);prev=np.zeros((r.n,r.k),int)
        for t in r.ordered.T:
            obs,label=r.lookup(t);new=obs.time>prev
            b=b.add(obs.subset(new));prev=obs.time
            obs,label=r.sort(obs,label,t)
            ready=r.ordered<=t[:,None]
            closed=obs.subset(ready)
            ok=counts(closed.answer)>=2
            live_ok=(counts(obs.answer)>=2)&ready
            active=(live_ok.any(1)|ready.all(1))&~done
            use=np.where(ok.any(1),ok.argmax(1),np.where(live_ok.any(1),live_ok.argmax(1),pick(closed)))
            z=record(r,t,b,obs,label,use,early=(t==self.first)&~ready.all(1))
            buf[active]=z[active];done|=active
        assert done.all()
        self.put('partial-repeat',buf)
        for k,x in self.diag.items():self.diag[k]=r.mean(x)
    def run(self):
        self.classical()
        if self.r.k==4:self.confirm()
        self.caps()
        return self.methods
