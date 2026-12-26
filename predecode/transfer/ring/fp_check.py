"""Diagnose any one-count GPU/CPU or BLAS-platform argmax boundary differences."""
import numpy as np
import torch as t
from torch.nn import functional as F

@t.no_grad()
def direct(weights,bytes_,depth,local,dtype):
    """Independent 256-center reference, no circular padding or unused tail."""
    w={k:v.to(dtype) for k,v in weights.items()}
    multi='blocks.1.0.weight' in w
    def norm(x,name):return F.layer_norm(x,(64,),w[name+'.weight'],w[name+'.bias'])
    def proj(x,name):return F.linear(x,w[name+'.weight'],w[name+'.bias'])
    def apply(x,i):
        key='blocks.'+str(i if multi else 0)+'.'
        return x+proj(F.gelu(proj(norm(x,key+'0'),key+'1')),key+'3')
    r=1<<(depth-1)
    inp=bytes_[128-r:384+r].long()
    h=F.embedding(inp,w['embed.weight'])
    for j in range(depth-1):
        gap=1<<j
        z=t.cat([h[gap:,:32],h[:-gap,32:]],-1)
        h=apply(z,j)
    if local:
        for j in range(depth-1,5):h=apply(h,j)
    fused=t.cat([h[:256,:32],h[r+1:,32:]],-1)
    return proj(norm(apply(fused,5),'norm'),'head')

@t.no_grad()
def compare(prior,now,tokens,weights,depth,local=False):
    """Keep local predictions as calculated. Diagnose any mismatched window rather than editing it."""
    assert prior.shape==now.shape and prior.shape[1]==2 and len(tokens)==len(prior)
    loss=float(np.abs(prior[:,1]-now[:,1]).max())
    count=(prior[:,0]-now[:,0])*256
    assert np.array_equal(count,np.rint(count))
    assert loss<1e-4,loss
    report=dict(bpb_error=loss,hit_difference=int(np.abs(count).sum()),boundaries=[])
    for idx in np.flatnonzero(count):
        raw=tokens[int(idx)]
        logits=direct(weights,raw,depth,local,t.float64)
        as_float=direct(weights,raw,depth,local,t.float32)
        y=raw[128:384].long()
        own=logits[t.arange(256),y]
        alternatives=logits.clone()
        alternatives[t.arange(256),y]=-t.inf
        margin=own-alternatives.max(-1).values
        worst=float((logits-as_float.double()).abs().max())
        # Preserve evidence at the top-label boundary, including the double precision choice.
        near=t.where(margin.abs()<1e-4)[0]
        hits64=int((margin>0).sum())
        a=int(prior[idx,0]*256);b=int(now[idx,0]*256)
        report['boundaries'].append(dict(window=int(idx),previous=a,current=b,direct64=hits64,
             max_logits_fp32_vs_fp64=worst,positions=near.tolist(),margins=margin[near].tolist()))
        # If differences cannot be attributed to an explicitly identified floating-point
        # boundary, keep a hard failure. This does not substitute a theory of hardware error.
        assert max(a,b,hits64)-min(a,b,hits64)<=len(near),report
        assert worst<1e-4,report
    if report['hit_difference']:print('numerical boundary',report,flush=True)
    return report
