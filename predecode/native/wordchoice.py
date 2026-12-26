"""BJ. A shared exit vector plus sparse earlier readouts for candidates distinguished only by their input history."""
import torch as t
import torch.nn.functional as F
import numpy as np
from itertools import chain
class History:
    def __init__(self,tok):self.tok=tok;self.parts={}
    def text(self,i):
        if i not in self.parts:self.parts[i]=self.tok.decode([int(i)],skip_special_tokens=False)
        return self.parts[i]
    def parse(self,ids):
        """A missing successor can never certify a word-ending. Never read a target or target length."""
        pieces=list(map(self.text,ids))
        whole=set();stem=set();seen=set(ids);continuation=set()
        for i,(piece,succ) in enumerate(zip(pieces,pieces[1:])):
            more=bool(succ and succ[0].isalpha())
            begin=bool(piece and piece[0].isspace() and piece.strip().isalpha())
            if begin:
                (stem if more else whole).add(ids[i])
            if i>=1 and ids[i]==ids[-1] and more:continuation.add(ids[i+1])
        whole-=stem
        # A purely label-independent baseline: previous successors of the longest repeated suffix.
        followers=set()
        for depth in range(min(8,len(ids)-1),0,-1):
            suffix=ids[-depth:]
            followers={ids[j+depth] for j in range(len(ids)-depth) if ids[j:j+depth]==suffix}
            if followers:break
        return [whole,stem,continuation,followers,seen]
    def masks(self,prefixes,device):
        flags=[self.parse(x) for x in prefixes]
        def index(sets):
            pairs=[(i,j) for i,s in enumerate(sets) for j in sorted(s)]
            return (t.tensor(pairs,device=device,dtype=t.long).reshape(-1,2).T).unbind(0)
        return {key:index(s) for key,s in zip(('whole','stem','follows','suffix','all'),zip(*flags))}
def replace(x,mask,y):
    r=x.clone()
    if t.is_tensor(y) and y.shape==x.shape:r[mask]=y[mask]
    else:r[mask]=y
    return r
def boost(x,mask,s):
    r=x.clone();r[mask]+=s
    return r
def shifted(x,mask,offset,scale=1.):
    r=x.clone();r[mask]+=scale*offset[mask]
    return r
def centered_replacement(net,basis,alt,mask,slow_score=None):
    """One full head, one cached mean row, plus head rows at the masked indices only."""
    base=net.unembed(basis) if slow_score is None else slow_score
    if not hasattr(net,'shape_average'):net.shape_average=net.head.float().mean(0)
    i,j=mask
    r=base.clone()
    if len(j):
        delta=alt.float()-basis.float()
        means=delta@net.shape_average
        r[i,j]+=(delta.index_select(0,i)*net.head.index_select(0,j).float()).sum(-1)-means[i]
    return r
def split_mass(ref,alternative,which=None):
    """Hold probabilities outside the group fixed, or hold conditional probabilities inside fixed."""
    if which is None:
        raise ValueError('empty routing policy')
    i,j=which
    def partitions(z):
        u=z.new_full((len(z),),float('-inf'))
        u.scatter_reduce_(0,i,z[i,j],reduce='amax',include_self=True)
        s=z.new_zeros(len(z))
        s.scatter_add_(0,i,(z[i,j]-u[i]).exp())
        return u[i]+s[i].log()
    # Evaluate only the addressed rows, including when a group is absent in part of the batch.
    shift=partitions(alternative)-partitions(ref)
    mass=ref.clone();internal=ref.clone()
    mass[i,j]+=shift
    internal[i,j]=alternative[i,j]-shift
    return mass,internal
def rules(net,fixed,masks,extended=True):
    """Each input row represents one next-token query with the original causal prefix."""
    h=fixed
    x10,x9,x8=map(net.exit,(h[10],h[9],h[8]))
    xlat=net.exit(h[9]+(h[9]-h[8]))
    full,l9,l8,fast=map(net.unembed,(x10,x9,x8,xlat))
    mean=full.mean(1,keepdim=True);shift=fast-full
    centered=shift-shift.mean(1,keepdim=True)
    rel=fast.log_softmax(1)-full.log_softmax(1)
    whole,stem,allseen,follow,longest=[masks[k] for k in ('whole','stem','all','follows','suffix')]
    yield 'full',full
    yield 'raw9',l9
    yield 'raw8',l8
    yield 'extrap9',fast
    yield 'extrap10',net.unembed(net.exit(h[10]+(h[10]-h[9])))
    yield 'logits9',l9+(l9-l8)
    yield 'half',full+.5*(fast-full)
    yield 'earlier',net.unembed(net.exit(h[9]+.5*(h[9]-h[8])))
    yield 'next',net.unembed(net.exit(h[9]+1.5*(h[9]-h[8])))
    yield 'step9',net.unembed(net.exit(h[10]+.5*(h[9]-h[8])))
    sparse=centered_replacement(net,x10,xlat,whole,full)
    yield 'whole',sparse
    mass,inside=split_mass(full,sparse,whole)
    yield 'whole-mass',mass
    yield 'whole-inside',inside
    yield 'inside-copy',boost(inside,allseen,2.)
    yield 'inside-whole-plus',boost(inside,whole,1.)
    yield 'inside-whole-plus2',boost(inside,whole,2.)
    yield 'inside-whole-plus4',boost(inside,whole,4.)
    yield 'whole-logp',shifted(full,whole,rel)
    yield 'whole-mid',shifted(full,whole,centered,.5)
    partial=centered_replacement(net,xlat,x10,stem,fast)
    yield 'stem',partial
    mass2,inside2=split_mass(fast,partial,stem)
    yield 'stem-mass',mass2
    yield 'stem-inside',inside2
    yield 'stem-logp',shifted(fast,stem,-rel)
    yield 'wrong-time',centered_replacement(net,x10,xlat,stem,full)
    yield 'whole-all',shifted(full,allseen,centered)
    yield 'dual',shifted(shifted(full,whole,centered),stem,centered,-.5)
    yield 'whole-plus',boost(shifted(full,whole,centered),whole,1.)
    yield 'half-both',shifted(shifted(.5*(full+fast),whole,centered,.5),stem,centered,-.5)
    for k,target in [('copy',allseen),('complete',whole),('follow',longest)]:
        for i,add in enumerate([1.,2.,4.]):yield k+'-'+str(i),boost(full,target,add)
    yield 'copy-fast',boost(fast,allseen,2.)
    yield 'stem-copy',boost(shifted(fast,stem,-centered),allseen,2.)
    yield 'whole-copy',boost(shifted(full,whole,centered),allseen,2.)
    if not extended:return
    yield 'rms-time',net.unembed(net.exit(.5*h[10]+.5*(2*h[9]-h[8])))
    yield 'do-early',full+.5*(full-l8)
    yield 'do-late',full+.5*(full-l9)
    yield 'do-first',full+.75*(full-net.unembed(net.exit(h[1])))
    yield 'pulse',net.unembed(net.exit(h[10]+(h[9]-h[8])))
    yield 'temperature-085-fast',.85*fast
    yield 'temperature-115-fast',1.15*fast
    yield 'temperature-085-full',.85*full
    yield 'temperature-115-full',1.15*full
    yield 'pulse-minus',net.unembed(net.exit(h[10]-(h[9]-h[8])))
    # Erase complete-vs-fragment associations, keeping both class sizes on each prompt.
    rng=np.random.default_rng(62541)
    candidates=[[] for _ in range(len(full))]
    for b in (whole,stem):
        for i,j in zip(*[x.tolist() for x in b]):candidates[i].append(j)
    sizes=t.bincount(whole[0],minlength=len(full)).tolist()
    assignments=[(i,int(j)) for i,entries in enumerate(candidates) for j in rng.permutation(entries)[:sizes[i]]]
    placebo=t.as_tensor(assignments,device=full.device,dtype=t.long).view(-1,2).T.unbind()
    yield 'shuffle',shifted(full,placebo,centered)
    yield 'follow-split',boost(full,follow,2.)
    yield 'delay',shifted(shifted(full,whole,centered),follow,centered,-.25)
    yield 'sum',net.unembed(net.exit(h[8]+2*(h[8]-h[7])))
    yield 'earlier075',net.unembed(net.exit(h[9]+.75*(h[9]-h[8])))
    yield 'earlier125',net.unembed(net.exit(h[9]+1.25*(h[9]-h[8])))
    yield 'earlier2',net.unembed(net.exit(h[9]+2.*(h[9]-h[8])))
    # Post-pilot additional baselines. All are unchanged across independent domains.
    early=full+.5*(full-l8)
    yield 'early-copy',boost(early,allseen,2.)
    yield 'logits-copy',boost(2*l9-l8,allseen,2.)
    yield 'early-25',full+.25*(full-l8)
    yield 'early-75',full+.75*(full-l8)
    yield 'early-stem',centered_replacement(net,x10+.5*(x10-x8),x10,stem,early)
    yield 'early-stem-copy',boost(centered_replacement(net,x10+.5*(x10-x8),x10,stem,early),allseen,2.)
def score(methods,targets):
    result=[];labels=[]
    for name,l in methods:
        v=l.log_softmax(1);ids=l.argmax(1)
        if not result:ref=v;prob=v.exp();baseline=ids
        nll=-v.gather(1,targets[:,None]).squeeze(1)
        kl=(prob*(ref-v)).sum(1)
        result.append(t.stack([nll,(ids==targets).float(),(ids==baseline).float(),kl,ids.float()],1))
        labels.append(name)
    return labels,t.stack(result)
