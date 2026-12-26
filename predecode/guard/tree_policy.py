"""Causal multi-source draft policies for the tree experiment. No future verification in policy code."""
import heapq
from guard.certificate import spine,build,needed,paths,size
from guard.online import Session,key
from guard.oracle import join,clairvoyant,timeline

POLICIES=('single','early','bank','deep','always','always8','plain','closed','raw','pair','copies','ranked')
PAIR={'plain':'early','closed':'early','raw':'deep','pair':'deep'}
CLOSE=('closed','pair')
def candidates(h,bound):
    v=h.words;n=len(v);out=[]
    for j in reversed(h.pos[v[-1]][:-1]):
        d=1
        while d<bound and j>=d and v[n-1-d]==v[j-d]:d+=1
        out.append((d,j+1))
    return out
def local(h,mode):
    if mode=='deep':return h.local()[0]
    if mode=='early':
        opts=candidates(h,4)
        if not opts:return []
        best=max(opts,key=lambda x:(x[0],-x[1]))[1]
        return h.words[best:best+h.w]
    raise KeyError(mode)
def alt(h,mode):
    # Stronger history-only control with two distinct continuations. The second control
    # ranks prefixes of multiple historical copies and bank by a fixed decreasing score.
    opts=sorted(candidates(h,64),reverse=True)
    words=h.words;streams={}
    for d,pos in opts:
        q=tuple(words[pos:pos+h.w])
        if q in streams:continue
        streams[q]=min(.995,.38+.115*(d-1))
        if mode=='copies' and len(streams)==2:return build(streams)
        if len(streams)>=8:break
    if mode=='copies':return build(streams)
    bank=tuple(h.lex.extend(key(words),[],h.w))
    streams[bank]=max(streams.get(bank,0.),.65)
    weights={}
    for i,(q,priority) in enumerate(streams.items()):
        for j in range(1,len(q)+1):
            a=q[:j]
            weights[a]=weights.get(a,0.)+priority**j/(1+.18*i)
    nodes=sorted(weights,key=lambda path:(-weights[path],len(path),path))
    return build(nodes[:2*h.w])

def fresh(h,mode):
    if mode=='single':return {}
    if mode=='bank':return spine(h.lex.extend(key(h.words),[],h.w))
    if mode in ('always','always8'):return spine(h.lex.extend(key(h.words),h.local()[0],h.w))
    if mode in ('copies','ranked'):return alt(h,mode)
    if mode in PAIR:return join(fresh(h,PAIR[mode]),fresh(h,'bank'))
    return spine(local(h,mode))

class Policy:
    def __init__(self,mode,prompt,lex,width=4):
        self.mode=mode
        self.h=Session('deep',prompt,lex,width*2 if mode=='always8' else width)
        self.old={}
        self.extra=0;self.extra_steps=0;self.changes=0;self.refreshes=0
        self.ends=[];self.offset=len(prompt)
    def refresh(self):
        self.new=fresh(self.h,self.mode);self.refreshes+=1
        if self.mode in CLOSE:self.old=join(self.new,self.old)
    def plan(self,left,eos):
        if not self.ends or self.mode not in CLOSE:self.refresh()
        raw=needed(self.new,left,eos)
        self.raw=raw
        if self.mode not in CLOSE:return raw
        full=needed(self.old,left,eos)
        more=size(full)-size(raw)
        assert more>=0
        self.extra+=more;self.extra_steps+=more>0
        return full
    def commit(self,words,terminal):
        q=self.raw
        for i,v in enumerate(words):
            if i+1<len(words) and v not in q:
                self.changes+=1;break
            q=q.get(v,{})
        for i,v in enumerate(words):
            self.h.feed(v)
            if self.mode in CLOSE and (not terminal or i+1<len(words)):
                self.old=self.old.get(v,{})
                self.refresh()
        self.ends.append(len(self.h.words)-self.offset)

def audit(prompt,output,lex,mode,ends,eos):
    if mode not in PAIR:return {}
    if set(output[:-1])&set(eos):raise AssertionError
    # Regenerate source proposals from confirmed prefixes, even inside old calls.
    # No operation in the independent shortest path algorithm uses the online tree.
    h=Session('deep',prompt,lex,4)
    a=[];b=[]
    for v in output:
        a.append(fresh(h,PAIR[mode]));b.append(fresh(h,'bank'))
        h.feed(v)
    sources=[lambda p:a[len(p)],lambda p:b[len(p)]]
    scores=clairvoyant(output,sources,eos=eos)
    hard=clairvoyant(output,sources,eos=eos,truncate=False)
    gap=[u-v for u,v in zip(timeline(ends),scores)]
    assert min(gap)>=0
    if mode in CLOSE:assert max(gap)==0
    return dict(oracle=scores[-1],untruncated=hard[-1],worst_prefix=max(gap),bad_positions=sum(g>0 for g in gap))
