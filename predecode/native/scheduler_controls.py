"""Adaptive recurrence controls including the controller of arXiv:2609.36653, sec 4.1."""
from rates import *
def taps(m,h,K,scope='prefix',sizes=None,beta=.8,gamma=1.5,rho=.275,clamp=(.8,1.2),warm=1,eps=1.e-8,returnpath=False):
    """prefix: each state reads statistics of causal positions only.
    last: one coefficient per actual prompt, suitable for last-token predictions ONLY.
    single: each position uses its own state only (independent of other update statistics).
    prompt: prompt-wide coefficient, then a fresh single-position controller for each new query with cached keys.
    """
    assert scope in ('prefix','last','single','prompt')
    B,T,D=h.shape;pos=t.arange(1,T+1,device=h.device)[None,:]
    if scope in ('last','prompt'):
        if sizes is None:sizes=t.full((B,),T,dtype=t.long,device=h.device)
        assert sizes.shape==(B,)
        mask=(pos<=sizes[:,None])
    def energy(x):
        val=x.square().mean(-1)
        if scope in ('last','prompt'):
            aggregate=((val*mask).sum(-1)/sizes)[:,None]
            if scope=='last':return aggregate
            return t.where(mask,aggregate,val)
        if scope=='prefix':return val.cumsum(1)/pos
        return val
    M=0.;v=0.;E=[]
    for j in range(K):
        delta=m.step(h,None,j)-h
        q=(1-beta)/(1-beta**(1+j))
        M=(1-q)*M+q*delta
        v=(1-q)*v+q*energy(delta)
        P=energy(M)
        S=(v-P).clamp(min=0)
        Bval=(P-gamma*S)/(P+gamma*S+eps)
        eta=(1.+rho*Bval).clamp(*clamp)
        if j<warm:eta=t.ones_like(eta)
        h=h+eta[:,:,None]*delta
        E.append(eta)
    if returnpath:return h,t.stack(E)
    return h
def early(m,x,k):
    v=x[:,:1]
    for j in range(m.L-k):v=m.step(v,None,j)
    h=t.cat([v,x[:,1:]],1)
    for j in range(k):h=m.step(h,None,j)
    return h
def primary(m,z,k,cut=3):
    yield 'raw',m.exit(z[k])
    yield 'leading',m.exit(early(m,z[0],k))
    yield 'repeat',m.exit(z[k]+(m.L-k)*(z[k]-z[k-1]))
    yield 'hcd',m.exit(z[k]+.75*(z[k]-z[1]))
    yield 'zcd',m.exit(z[k])+.75*(m.exit(z[k])-m.exit(z[1]))
    yield 'taps-prefix',m.exit(taps(m,z[0],k))
    yield 'taps-local',m.exit(taps(m,z[0],k,'single'))
    yield 'taps-fast',m.exit(taps(m,z[0],k,gamma=.3,rho=.75,clamp=(.65,2.0),warm=cut))
    for j in sorted(set([0,1,2,cut,k-1])):
        for scope in ('all','first','rest'):
            rate=(k-j)/(m.L-j)
            x=z[j]
            if scope=='all':x=x*rate
            elif scope=='first':x=t.cat([x[:,:1]*rate,x[:,1:]],1)
            else:x=t.cat([x[:,:1],x[:,1:]*rate],1)
            for i in range(j,k):x=m.step(x,None,i)
            yield 'radius-'+str(j)+'-'+scope,m.exit(x)
    for resolution in ('turn','layer','branch'):
        for j in sorted(set([0,cut])):
            table=t.ones((k,2*m.core,2),device=m.dev)
            table[j:]=(m.L-j)/(k-j)
            yield f'boost-{resolution}-{j}',m.exit(propagate(m,z[0],table,None,resolution))
