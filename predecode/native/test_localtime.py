"""Conservation and causality checks for different budgets and all cache rules."""
from localtime import *
from test_cache import tiny
@t.no_grad()
def verify(m,u,full=True):
    exact=[]
    def check(key,x,y):
        rel=float((x-y).norm()/y.norm().clamp(min=1e-10))
        if not rel<.0002:raise AssertionError((key,rel))
        exact.append((key,rel))
    first=t.full_like(u[:,:1],17)
    target,_=m.trajectory(t.cat([first,u],1))
    direct,_=m.trajectory(u)
    kv,traj=sender(m,m.E[first[:,0]])
    check('sender',traj,t.stack([r[:,0] for r in target],1))
    kv0,_=sender(m,m.E[u[:,0]])
    for k in ([4,7,8,10] if full else [8]):
        plain=LocalTime(m)
        h=plain.consume(u,k)
        check('plain',h,direct[k])
        per=m.w['model.layers.layers.0.self_attn.k_proj.weight'].shape[0]
        assert plain.entries()==u.numel()*k//len(u)
        assert plain.size()==plain.entries()*len(u)*2*m.core*per*h.element_size()
        original=LocalTime(m,basepos=1).consume(u,k)
        check('shift',original,direct[k])
        explicit=LocalTime(m,kv)
        early=explicit.consume(u,k,'natural')
        check('explicit',early,target[k][:,1:])
        # Removing the historical position 0, replace it with an unaltered virtual copy.
        check('removed',LocalTime(m,kv0).consume(u[:,1:],k,m.L),direct[k][:,1:])
        x=direct[0].clone();x[:,0]=direct[m.L-k][:,0]
        for j in range(k):x=m.step(x,None,j)
        check('first-lead',LocalTime(m,kv0).consume(u[:,1:],k),x[:,1:])
        # A leading virtual token equals the explicit one ahead of the others.
        x=target[0].clone();x[:,0]=target[m.L-k][:,0]
        for j in range(k):x=m.step(x,None,j)
        q=LocalTime(m,kv)
        check('virtual-lead',q.consume(u,k),x[:,1:])
        lengths=[1,3,u.shape[1]-5,1] if full else [4,u.shape[1]-4]
        q=LocalTime(m,kv)
        h=t.cat([q.consume(chunk,k) for chunk in u.split(lengths,1)],1)
        check('chunks',h,x[:,1:])
    if full:
        for clock in (kv,None):
            for rule in ['repeat','end','phase','kv','vk','last','rescale']:
                history=LocalTime(m,clock,rule)
                base=history.consume(u[:,:4],6)
                a,b,c=history.clone(),history.clone(),history.clone()
                x=a.consume(u[:,4:],10)
                # Additional equal-depth splits are equivalent if the mapper preserves same-depth indices.
                y=t.cat([b.consume(s,10) for s in u[:,4:].split([3,u.shape[1]-7],dim=1)],1)
                if rule!='last':check(rule+'-split',x,y)
                changed=u[:,4:].clone();changed[:,-1]=2
                check(rule+'-future',x[:,:-1],c.consume(changed,10)[:,:-1])
                assert len(history.history)==1 and history.tokens==4*6
                output=history.consume(u[:,4:],7,keep=False)
                assert len(history.history)==1 and history.tokens==4*6
                check(rule+'-counterfactual',output,history.consume(u[:,4:],7))
    print('equivalences',len(exact),'worst',max(exact,key=lambda x:x[1]),flush=True)
    return exact
if __name__=='__main__':
    t.set_num_threads(1);t.manual_seed(2171);net=tiny()
    verify(net,t.randint(0,len(net.E),(3,13)))
