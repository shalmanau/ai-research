"""A maximal soft-word component under a likelihood floor and a prescribed greedy word.

P is the frozen decoder. Q is a distribution over completed, previously seen words.
Use (1-alpha) P + u Q + (alpha-u) D, where D follows the prescribed word.
A completed branch emits its preferred boundary token and returns to P.
"""
from trie_fit_data import *
from dataclasses import dataclass

def inequalities(word,scores,others):
    """Unnormalized next-child deficits on a given path; each lexical branch diverges once."""
    width=len(others)
    active=np.ones(width,dtype=bool)
    completed=np.zeros(width)
    current=1.
    gaps=[];coef=[];q_event=None
    spell=list(word)+[scores['boundary']]
    for i,chosen in enumerate(spell):
        x=scores['path'][i][0]
        follow=np.full(width,-1)
        finish=np.zeros(width,dtype=bool)
        for k in np.flatnonzero(active):
            w=others[k]
            if len(w)>i:follow[k]=w[i]
            else:
                assert len(w)==i
                follow[k]=scores['boundary_path'][i]
                finish[k]=True
        yes=follow==chosen
        if i==len(word):
            q_event=(yes&finish).astype(float)+completed*scores['boundary_mass']
            p_event=current*scores['boundary_mass']
        # The strongest remaining old token without an additional deterministic boost
        # and every distinct proposed lexical rival cover the full comparison.
        competitors=scores['competitors'][i]
        assert set(follow[active&~yes])==set(w for w,_ in competitors)
        for rival,prob in [(None,scores['strongest_other'][i]),*competitors]:
            gaps.append(current*(prob-x))
            delta=completed*(prob-x)-yes
            if rival is not None:delta=delta+(follow==rival)
            coef.append(delta)
        completed=completed*x+(yes&finish)
        current*=x
        active=yes&~finish
    return np.asarray(gaps),np.stack(coef),float(p_event),q_event

def feats(lex):
    # Purely frozen states, visible words, suffix matches and prior token probability.
    if not lex['words']:return np.zeros((1,10)),np.zeros(9)
    cache,count,cos,last,gap,length,overlap,p,position=np.asarray(lex['stats']).T
    rank=np.argsort(cache)
    lead=rank[-1]
    margin=cache[lead]-cache[rank[-2]] if len(rank)>1 else 4.
    v=np.stack([cache-cache.max(),np.log(count),cos*2,last*2,
        np.log(gap)/2,np.log(length),np.log1p(overlap),np.log(p.clip(1.e-14))/5,
        position/T,1.*(cache==cache.max())],1)
    g=np.array([1.,np.log(len(count)),margin/2,cos.max()*2,np.log1p(overlap.max()),
                np.log(p.max().clip(1.e-14))/5,np.log(count.max()),np.log(gap.min())/2,np.log(length[lead])])
    return v.clip(-12.,12.),g.clip(-8.,8.)

def example(row):
    words=row['lex']['words']
    features,context=feats(row['lex'])
    i=row['rules']['cache']
    present=i>=0
    if present:
        selected=row['proposals'][i]
        k=words.index(selected)
        a,b,_,_=inequalities(selected,row['paths'][i],words)
        assert np.allclose(b[:,k],-1.,rtol=0.,atol=1.e-10)
    else:
        selected=[]
        k=0
        a=np.zeros(1);b=-np.ones((1,1))
    # Use the actual proposal's own native pass for an identical reference path;
    # batched FP32 kernels can differ by more than a strict winner's tiny margin.
    ref=row['paths'][i] if present and selected==row['gold'] else row['reference']
    u,v,prob,event=inequalities(row['gold'],ref,words)
    if not present:
        v=np.zeros((len(u),1));event=np.zeros(1)
    avail=row['ledger']['0.003'][0][LEDGERS.index('temper')]+.003
    return dict(feature=features,context=context,anchor=k,exists=present,
          same=selected==row['gold'],credit=avail,orig=prob,answer=event,
          m=a,d=b,m_ref=u,d_ref=v,doc=row['doc'],topic=row['group'])

def array(rows):
    parts=[example(r) for r in rows]
    n=len(parts)
    w=max(len(r['feature']) for r in parts)
    l=max(len(r['m']) for r in parts)
    h=max(len(r['m_ref']) for r in parts)
    out={}
    for k in ('anchor','exists','same','credit','orig','doc','topic','context'):
        out[k]=np.asarray([r[k] for r in parts])
    out.update(feature=np.zeros((n,w,10)),mask=np.zeros((n,w),bool),answer=np.zeros((n,w)),
               m=np.full((n,l),-10.),d=np.zeros((n,l,w)),
               m_ref=np.full((n,h),-10.),d_ref=np.zeros((n,h,w)))
    for i,r in enumerate(parts):
        nw,nl,nh=len(r['feature']),len(r['m']),len(r['m_ref'])
        out['feature'][i,:nw]=r['feature']
        out['mask'][i,:nw]=True
        out['answer'][i,:nw]=r['answer']
        out['m'][i,:nl]=r['m']
        out['d'][i,:nl,:nw]=r['d']
        out['m_ref'][i,:nh]=r['m_ref']
        out['d_ref'][i,:nh,:nw]=r['d_ref']
    return {k:t.as_tensor(v) for k,v in out.items()}

class Weights(nn.Module):
    def __init__(self):
        super().__init__()
        self.word=nn.Parameter(t.zeros(10,dtype=t.double))
        self.mass=nn.Parameter(t.zeros(9,dtype=t.double))
    def forward(self,b,prior='cache',alpha=None):
        f=b['feature']
        if prior=='cache':raw=f[:,:,0]+f@self.word
        elif prior=='uniform':raw=f[:,:,0]*0.
        elif prior=='count':raw=f[:,:,1]
        elif prior=='sharp':raw=2.*f[:,:,0]
        elif prior=='soft':raw=.5*f[:,:,0]
        elif prior=='flat':raw=.25*f[:,:,0]
        else:raise ValueError(prior)
        q=t.softmax(raw.masked_fill(~b['mask'],-t.inf),1)
        desired=.5*t.sigmoid(b['context']@self.mass)
        if alpha is not None:desired=t.full_like(desired,alpha)
        return q,desired

def arm_value(b,q,w,mode='forced',counter=False):
    vmax=t.minimum(-t.expm1(-b['credit']),t.full_like(w,.5))
    # Work in final normalized mixture proportions. The base enjoys a lower bound 1-alpha.
    D=b['m'].amax(1)
    slack=t.minimum(t.full_like(D,1.e-9),.1*(1.-D).clamp_min(0.))
    minw=((D+slack)/(1.+D).clamp_min(1.e-12)).clamp(0,.5)
    eligible=b['exists']&(minw<=vmax)
    if mode=='free':
        alpha=t.minimum(w,vmax)*b['exists']
    elif mode=='smallest':alpha=minw*eligible
    else:alpha=t.minimum(vmax,t.maximum(w,minw))*eligible
    if mode in ('free','unforced'):u=alpha
    elif mode in ('single','smallest'):u=t.zeros_like(alpha)
    elif mode in ('forced','middle','fallback','half-search','robust','anchor-bound'):
        denom=(1.+(b['d']@q.unsqueeze(2)).squeeze(2)).clamp_min(0.)
        numer=alpha[:,None]-(1.-alpha[:,None])*b['m']-slack[:,None]
        upper=t.where(denom>1.e-12,numer/denom.clamp_min(1.e-12),t.inf).amin(1)
        u=t.minimum(alpha,upper.clamp_min(0.))
        if mode=='middle':u=u*.5
        if mode=='fallback':u=t.where(u>=alpha,alpha,0.)
        if mode=='half-search':
            level=t.floor(t.log2((u/alpha.clamp_min(1.e-300)).clamp(0.,1.)))
            u=t.minimum(u,alpha*t.exp2(level))
        if mode in ('robust','anchor-bound'):
            probability=q.gather(1,b['anchor'][:,None]).squeeze(1)
            cap=(2.*(1.-probability)).clamp_min(0.) if mode=='anchor-bound' else t.full_like(D,2.)
            bound=(alpha-(1.-alpha)*D-slack).clamp_min(0.)
            tested=t.where(cap>0.,bound/cap.clamp_min(1.e-300),alpha)
            u=t.minimum(alpha,tested)
            assert (u<=upper.clamp_min(0.)+1.e-10).all()
    else:raise ValueError(mode)
    branch=(q*u[:,None]).scatter_add(1,b['anchor'][:,None],(alpha-u)[:,None])
    mass=(b['answer']*branch).sum(1)
    prob=(1-alpha)*b['orig']+mass
    loss=-prob.log()
    if not counter:return loss
    # Compare every possible winning token, even when a soft mixture changes the winner.
    query_max=((1.-alpha[:,None])*b['m_ref']+(b['d_ref']@branch.unsqueeze(2)).squeeze(2)).amax(1)
    candidate_max=((1.-alpha[:,None])*b['m']+(b['d']@branch.unsqueeze(2)).squeeze(2)).amax(1)
    chosen=(candidate_max<0)&b['exists']
    hit=query_max<0
    if mode not in ('free','unforced'):
        assert chosen[eligible].all()
        assert (alpha<=vmax+1.e-10).all()
        assert (prob<=1.+1.e-10).all() and (prob>0.).all()
        assert hit[eligible&b['same']].all()
        # At a selected word's first boundary, stop there. A longer spelling
        # that incidentally shares a punctuation token is a different offer.
        hit=t.where(eligible,b['same'],hit)
    assert t.allclose(branch.sum(1),alpha,rtol=0.,atol=1.e-10)
    bound=-t.log1p(-alpha)
    excess=loss+b['orig'].log()
    assert (excess<=bound+1.e-10).all() and (bound<=b['credit']+1.e-10).all()
    return dict(nll=loss,delta=excess,hit=hit,origin=b['m_ref'].amax(1)<0,chosen=chosen,
        covered=eligible,exists=b['exists'],proposal=b['same'],visible=b['answer'].amax(1)>0,
        alpha=alpha,soft=u,anchor=alpha-u,bound=bound,peak_gap=D)

@dataclass(frozen=True)
class Fit:
    method:str
    n:int
    steps:int
    batch:int=16
    lr:float=.055

def fit(data,plan,seed):
    tic=time.monotonic()
    head=Weights()
    opt=t.optim.AdamW(head.parameters(),lr=plan.lr,weight_decay=.01)
    rng=np.random.default_rng(seed+51677)
    total=plan.steps*plan.batch
    ids=np.concatenate([rng.permutation(plan.n) for _ in range(math.ceil(total/plan.n))])[:total]
    history=[]
    for j in range(plan.steps):
        batch=take(data,ids[j*plan.batch:(j+1)*plan.batch])
        q,alpha=head(batch)
        loss=arm_value(batch,q,alpha,plan.method).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append([j+1,float(loss.detach()),float(grad)])
    record=dict(seed=seed,plan=asdict(plan),order=rowhash(ids),seconds=time.monotonic()-tic,
          history=history,parameters=sum(p.numel() for p in head.parameters()),sha=digest(head),
          weights={k:v.tolist() for k,v in head.state_dict().items()})
    return head.eval(),record
