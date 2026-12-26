"""Cache equivalence for prefixes, mixed-depth suffixes, variable chunks and timeline changes."""
from tempo import *
from test_cache import tiny
import hashlib
def signature(array):
    return hashlib.sha256(array.cpu().numpy().tobytes()).hexdigest()
@t.inference_mode()
def check(m,long=False):
    data=t.randint(0,len(m.E)-1,(1 if long else 3,16 if long else 19),device=m.dev)
    x,y=data[:,:11],data[:,11:]
    B,N=x.shape;T=y.shape[1]
    bank=build_slots(m)['foreign']
    res=[];arg=[];total=0
    def audit(h,z,label):
        nonlocal total
        err=float((h-z).norm()/z.norm())
        val=m.unembed(h).argmax(-1);ref=m.unembed(z).argmax(-1)
        mismatches=int((val!=ref).sum())
        assert err<5e-4,(label,err,mismatches)
        res.append(err);arg.append(mismatches)
        total+=val.numel()
    for compact in ([True] if long else [True,False]):
        for p in ([8] if long else [6,8,10]):
            for slot in ([bank] if long else [bank,None]):
                c=Context(m,B,N,p,slot,compact=compact)
                r=LocalTime(m,slot)
                old=r.consume(x,p)
                new=c.prefill(x)
                audit(m.exit(new),m.exit(old),'prefix')
                key=signature(c.buffer)
                assert r.size()==size(c.buffer)
                candidates=[(8,'end','active'),(10,'repeat','active')] if long else [
                    (k,rule,name) for k in (6,8,10) for rule in ('repeat','phase','end','kv','vk')
                    for name in (['active',p] if slot is not None and k!=p else ['active'])]
                for k,rule,name in candidates:
                    u=c.fork(T,k,rule,name)
                    ref=m.exit(r.consume(y,k,name,rule,keep=False))
                    sizes=[[T],[1]*T] if long else [[T],[1]*T,[2,T-3,1],[T-2,2]]
                    for sizes0 in sizes:
                        u.rewind()
                        got=t.cat([u.consume(w) for w in y.split(sizes0,dim=1)],1)
                        assert size(u.state)*p*N==size(c.buffer)*k*T
                        audit(got,ref,(p,k,rule,name,sizes0))
                    if not long and rule=='repeat':
                        g=u.generate(y[:,:1],T)
                        again=u.generate(y[:,:1],T)
                        assert t.equal(g,again)
                    assert key==signature(c.buffer)
                c.prefill(x)
                u.rewind()
                c.prefill(x)
                try:u.consume(y[:,:1])
                except AssertionError:pass
                else:raise AssertionError('stale suffix should be refused')
    print(m.tag,'checks',len(res),'max normwise relative error',max(res),'mismatches',sum(arg),'of',total)
def main():
    t.manual_seed(72737);t.set_num_threads(1)
    if 'real' in sys.argv:check(Llama('cpu'),True)
    else:check(tiny())
if __name__=='__main__':main()
